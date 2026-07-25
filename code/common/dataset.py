

import os
from pathlib import Path
from utils import *
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.nn.utils.rnn import pad_sequence
import random


class POIDataset(Dataset):
    def __init__(self, data_filename, data_time_filename, data_poitime_filename,
                 pois_coos_filename, group_filename, last_poi_group_filename,
                 divide_group, num_users, num_pois, padding_idx, args, device,
                 build_graphs=True, history_prefixes=None):

        # get all sessions and labels
        self.data = load_list_with_pkl(data_filename)  # data = [sessions_dict, labels_dict]
        self.dataset_dir = Path(data_filename).resolve().parent
        self.time_data = load_list_with_pkl(data_time_filename)  # data = [user_time_dict, user_last_time_dict]
        self.poitime_session_data=load_dict_from_pkl(data_poitime_filename) # data = user_poi_time_dict
        # self.last_poi_group_data=load_dict_from_pkl(last_poi_group_filename) # data = user_last_poi_group_dict
        
        self.sessions_dict = self.data[0]  # poiID starts from 0
        self.labels_dict = self.data[1]
        
        
        self.time_session_dict=self.time_data[0]
        self.last_time_dict=self.time_data[1]
        self.time_labels=self.time_data[2]

        # Chronological cross-session histories used by ISCE.  Every completed
        # session contributes its observed prefix *and* its target, rather than
        # only one target POI per session.  A query can see completed sessions
        # from earlier splits and earlier sessions in its own split, never its
        # current target or any future event.  Long histories keep only the
        # most recent ``max_history_len`` events.
        max_history_len = getattr(args, "max_history_len", 200)
        prefix_pois = {user: [] for user in self.sessions_dict}
        prefix_times = {user: [] for user in self.sessions_dict}
        for prefix in history_prefixes or []:
            prefix_data = load_list_with_pkl(f"{prefix}.pkl")
            prefix_time = load_list_with_pkl(f"{prefix}_time.pkl")
            for user in self.sessions_dict:
                for session, label, times, time_label in zip(
                        prefix_data[0][user], prefix_data[1][user],
                        prefix_time[0][user], prefix_time[2][user]):
                    prefix_pois[user].extend(session)
                    prefix_pois[user].append(label)
                    prefix_times[user].extend(times)
                    prefix_times[user].append(time_label)

        self.history_poi_dict = {}
        self.history_time_dict = {}
        for user in self.sessions_dict:
            completed_pois = list(prefix_pois[user])
            completed_times = list(prefix_times[user])
            for session_idx in range(len(self.sessions_dict[user])):
                key = f"{user}_{session_idx}"
                self.history_poi_dict[key] = completed_pois[-max_history_len:]
                self.history_time_dict[key] = completed_times[-max_history_len:]
                completed_pois.extend(self.sessions_dict[user][session_idx])
                completed_pois.append(self.labels_dict[user][session_idx])
                completed_times.extend(self.time_session_dict[user][session_idx])
                completed_times.append(self.time_labels[user][session_idx])
        
        self.pois_coos_dict = load_dict_from_pkl(pois_coos_filename)
        self.user_label_dict= load_dict_from_pkl(group_filename)
        self.args=args
                

        # definition
        self.num_users = len(self.user_label_dict)
        self.num_pois = num_pois
        # self.num_sessions = get_num_sessions(self.sessions_dict)
        self.padding_idx = -1
        self.distance_threshold = args.distance_threshold
        self.keep_rate = args.keep_rate
        self.device = device
        self.divide_group=divide_group

        # get user's trajectory, reversed trajectory and its length
        self.users_trajs_dict, self.users_trajs_labels_dict, self.users_trajs_lens_dict,self.users_trajs_lastpoi_group_dict = get_user_traj(self.sessions_dict,self.labels_dict) 
        self.users_traj_time_dict, self.users_traj_labels_time_dict,self.users_traj_time_lens_dict,_ = get_user_traj(self.time_session_dict, self.time_labels)
        # self.last_time_dict=get_traj_lasttime(self.time_session_dict)
        
        self.group_num={}
        self.group_number=args.divide_group[divide_group]
        for s in range(self.group_number):
            self.group_num[s] = 0
        self.time_label_dict = {i: int(i >= 48) for i in range(96)}
        
        if divide_group=='Time':
            for last_time_sessions in self.last_time_dict.values():
                for last_time in last_time_sessions:
                    self.group_num[self.time_label_dict[last_time]]+=1
        elif divide_group=='User':
            for user_traj in self.users_trajs_dict.values():
                user_idx=user_traj[0]
                self.group_num[self.user_label_dict[user_idx]]+=1
        elif divide_group=='POI':
            
            for last_poi in self.users_trajs_lastpoi_group_dict.values():
                self.group_num[int(self.pois_coos_dict[last_poi][0][2])]+=1
            
        # Query-only validation/test datasets must never construct their own
        # interaction graphs.  Their batches are evaluated against the graph
        # objects held by the clean training dataset.
        self.split_samples(divide_group)
        if not build_graphs:
            return

        dataset_mode = data_filename.split('/')[-1].split('.')[0]
        dataset_name=  data_filename.split('/')[-2]
        geo_cache = self.dataset_dir / f"{dataset_mode}_poi_geo_graph_matrix.pkl"
        if geo_cache.exists():
            self.poi_geo_graph_matrix = load_dict_from_pkl(str(geo_cache))
        else:
            # calculate poi-poi haversine distance and generate geographical adjacency matrix
            self.poi_geo_adj = gen_poi_geo_adj(num_pois, self.pois_coos_dict, self.distance_threshold)   # csr_matrix
            self.poi_geo_graph_matrix = normalized_adj(adj=self.poi_geo_adj, is_symmetric=False)
            save_dict_to_pkl(str(geo_cache), self.poi_geo_graph_matrix)
        self.poi_geo_graph = transform_csr_matrix_to_tensor(self.poi_geo_graph_matrix).to(device)
        
        
        
        if divide_group=='Time':
            self.HG_tp,self.HG_pt=self.get_graph(dataset_name,file_name="time_{}_H_tp.pkl".format(dataset_mode),graph_mode="time_poi",divide_group="time_poi",group_label_dict=self.time_label_dict)

            self.HG_tu,self.HG_ut=self.get_graph(dataset_name,file_name="time_{}_H_tu.pkl".format(dataset_mode),graph_mode="time_user",divide_group="time_user",group_label_dict=self.time_label_dict)
    
            self.HG_pu,self.HG_up=self.get_graph(dataset_name,file_name="{}_H_pu.pkl".format(dataset_mode),graph_mode="poi_user")

            self.HG_poi_src,self.HG_poi_tar=self.get_graph(dataset_name,file_name="{}_H_poi_src.pkl".format(dataset_mode),graph_mode="tran_poi")
            
        elif divide_group=='User':
            
            self.HG_tp,self.HG_pt=self.get_graph(dataset_name,file_name="{}_H_tp.pkl".format(dataset_mode),graph_mode="time_poi")
    
            self.HG_tu,self.HG_ut=self.get_graph(dataset_name,file_name="{}_H_tu.pkl".format(dataset_mode),graph_mode="time_user")

            self.HG_pu,self.HG_up=self.get_graph(dataset_name,file_name="user_{}_H_pu.pkl".format(dataset_mode),graph_mode="poi_user",divide_group="poi_user",group_label_dict=self.user_label_dict)

            self.HG_poi_src,self.HG_poi_tar=self.get_graph(dataset_name,file_name="{}_H_poi_src.pkl".format(dataset_mode),graph_mode="tran_poi",divide_group="User")
            
        else:
            self.HG_tp,self.HG_pt=self.get_graph(dataset_name,file_name="{}_H_tp.pkl".format(dataset_mode),graph_mode="time_poi")

            self.HG_tu,self.HG_ut=self.get_graph(dataset_name,file_name="{}_H_tu.pkl".format(dataset_mode),graph_mode="time_user")

            self.HG_pu,self.HG_up=self.get_graph(dataset_name,file_name="{}_H_pu.pkl".format(dataset_mode),graph_mode="poi_user")

            self.HG_poi_src,self.HG_poi_tar=self.get_graph(dataset_name,file_name="{}_H_poi_src.pkl".format(dataset_mode),graph_mode="tran_poi")
            
    def __len__(self):

        return len(self.users_trajs_dict)  
    
    def __getitem__(self, idx):
        traj_idx = str(list(self.users_trajs_dict.keys())[idx])
        user_idx= self.users_trajs_dict[traj_idx][0]
        traj_seq = self.users_trajs_dict[traj_idx][1]
        time_seq= self.users_traj_time_dict[traj_idx][1]
        last_time=time_seq[-1]
        traj_seq_len = self.users_trajs_lens_dict[traj_idx]
        user_seq_mask = [1] * traj_seq_len
       
       
        traj_labels=self.users_trajs_labels_dict[traj_idx]

        
        time_labels=self.users_traj_labels_time_dict[traj_idx]
        poi_group=int(self.pois_coos_dict[traj_seq[-1]][0][2])
        history_seq = self.history_poi_dict[traj_idx]
        history_time_seq = self.history_time_dict[traj_idx]
        history_len = len(history_seq)
        
        if self.divide_group=='User':
            group=self.user_label_dict[user_idx]
        elif self.divide_group=='Time':
            group=self.time_label_dict[last_time]
        elif self.divide_group=='POI':
            group= int(self.pois_coos_dict[traj_seq[-1]][0][2])
        

        sample = {
            "user_idx": torch.tensor(int(user_idx)).to(self.device),
            "user_seq": torch.tensor(traj_seq).to(self.device),
            "time_seq":  torch.tensor(time_seq).to(self.device),
            "user_seq_len": torch.tensor(traj_seq_len).to(self.device),
            "user_seq_mask": torch.tensor(user_seq_mask).to(self.device),
            "label": torch.tensor(traj_labels).to(self.device),
            "time_label":  torch.tensor(time_labels).to(self.device),
            "last_time": torch.tensor(last_time).to(self.device),
            "poi_group": torch.tensor(poi_group).to(self.device),
            "user_group": torch.tensor(
                self.user_label_dict[user_idx]).to(self.device),
            "time_group": torch.tensor(
                self.time_label_dict[last_time]).to(self.device),
            "group": torch.tensor(group).to(self.device),
            "session_idx": torch.tensor(
                int(traj_idx.rsplit("_", 1)[1])).to(self.device),
            "history_seq": torch.tensor(
                history_seq if history_seq else [-1]).to(self.device),
            "history_time_seq": torch.tensor(
                history_time_seq if history_time_seq else [-1]).to(self.device),
            "history_len": torch.tensor(history_len).to(self.device),
        }
        
        return sample
    
    
    
    
    
    
    def split_samples(self,divide_group=None):
        """Split the dataset into each group."""
        
        self.samples = {group: [] for group in range(self.group_number)}
       
        
        
        if divide_group=="User":
             for idx,traj_id in enumerate(self.users_trajs_dict.keys()):
                user_idx = self.users_trajs_dict[traj_id][0]
                group=self.user_label_dict[str(user_idx)]
                self.samples[group].append(idx)
               
        elif divide_group=="Time":
            for idx ,traj_time in enumerate(self.users_traj_time_dict.values()):
                times=traj_time[1]
                group=self.time_label_dict[times[-1]]
                self.samples[group].append(idx)
              
        elif divide_group=="POI":
            for idx,last_poi in enumerate(self.users_trajs_lastpoi_group_dict.values()):
                last_poi_group=int(self.pois_coos_dict[last_poi][0][2])
                # self.group_num[int(self.pois_coos_dict[last_poi][0][2])]+=1
                self.samples[last_poi_group].append(idx)
    
    
    
    
    def get_graph(self,dataset_name,file_name,graph_mode,divide_group=None,group_label_dict=None):
        cache_path = self.dataset_dir / f"{file_name}.pkl"
        if cache_path.exists():
            H_rc = load_dict_from_pkl(str(cache_path))
        else:
            if graph_mode==divide_group :
                if graph_mode=='time_poi':
                    # generate poi-session incidence matrix, its degree and hypergraph
                    # H_tp dict [T, P]   
                    H_rc = gen_sparse_H_time_poi(self.poitime_session_data, time_category=96, num_poi=self.num_pois,group_dict=group_label_dict,group_num=self.args.divide_group['Time'])
                elif graph_mode=='time_user':
                    H_rc = gen_sparse_H_time(self.time_session_dict, time_category=96, num_users=self.num_users,time_group_dict=group_label_dict,group_num=self.args.divide_group['Time'])    # H_tu dict [T, U]
                elif graph_mode=='poi_user':
                    # generate poi-session incidence matrix, its degree and hypergraph
                    H_rc = gen_sparse_H_user(self.sessions_dict, self.num_pois,  self.num_users,group_label_dict,self.args.divide_group['User'])    # H_pu dict [L, U]
                    
                for key,H in H_rc.items():
                    H_rc[key]=csr_matrix_drop_edge(H, self.args.keep_rate)
            else:
                if graph_mode=='time_poi':
                    # generate poi-session incidence matrix, its degree and hypergraph
                    # H_tp dict [T, P]   
                    H_rc = gen_sparse_H_time_poi(self.poitime_session_data, time_category=96, num_poi=self.num_pois)
                elif graph_mode=='time_user':
                    H_rc = gen_sparse_H_time(self.time_session_dict, time_category=96, num_users=self.num_users)    # H_tu dict [T, U]
                elif graph_mode=='poi_user':
                    # generate poi-session incidence matrix, its degree and hypergraph
                    H_rc = gen_sparse_H_user(self.sessions_dict, self.num_pois,  self.num_users)    # H_pu dict [L, U]
                elif graph_mode=='tran_poi':
                    # generate directed poi-poi hypergraph
                    H_rc = gen_sparse_directed_H_poi(self.users_trajs_dict, self.num_pois)    # [L, L]
                 # drop edge on csr_matrix H_pu
                H_rc=csr_matrix_drop_edge(H_rc, self.args.keep_rate)
            
            # self.H_pu = csr_matrix_drop_edge(self.H_pu, args.keep_rate)
            save_dict_to_pkl(str(cache_path), H_rc)
                 
        if graph_mode==divide_group:
            HG_rc={}
            HG_cr={} 
            # get degree of H_rc
            for key,H in H_rc.items():
                Deg_H_rc = get_hyper_deg(H)  # [T, T]
                # normalize poi-user hypergraph
                HG_rc[key]= Deg_H_rc * H   # [T, P]
                HG_rc[key] = transform_csr_matrix_to_tensor(HG_rc[key]).to(self.device)
                
                # generate session-poi incidence matrix, its degree and hypergraph
                Deg_H_cr = get_hyper_deg(H.T)    # [P, P]
                HG_cr[key] = Deg_H_cr * H.T    # [P, T]
                HG_cr[key] = transform_csr_matrix_to_tensor(HG_cr[key]).to(self.device)
        else:
            Deg_H_rc = get_hyper_deg(H_rc)  # [T, T]
            # normalize poi-user hypergraph
            HG_rc= Deg_H_rc * H_rc  # [T, P]
            HG_rc = transform_csr_matrix_to_tensor(HG_rc).to(self.device)
            
            # generate session-poi incidence matrix, its degree and hypergraph
            Deg_H_cr = get_hyper_deg(H_rc.T)    # [P, P]
            HG_cr = Deg_H_cr * H_rc.T   # [P, T]
            HG_cr = transform_csr_matrix_to_tensor(HG_cr).to(self.device)
        
        return HG_rc,HG_cr
    
    


class POIPartialDataset(Dataset):
    def __init__(self, full_dataset, user_indices):
        self.data = [full_dataset[i] for i in user_indices]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]





def _collate_items(items, padding_value=-1):
    """Pad one homogeneous list of samples."""
    return {
        "user_idx": torch.stack([item["user_idx"] for item in items]),
        "user_seq": pad_sequence(
            [item["user_seq"] for item in items], batch_first=True,
            padding_value=padding_value),
        "time_seq": pad_sequence(
            [item["time_seq"] for item in items], batch_first=True,
            padding_value=padding_value),
        "user_seq_len": torch.stack([item["user_seq_len"] for item in items]),
        "user_seq_mask": pad_sequence(
            [item["user_seq_mask"] for item in items], batch_first=True,
            padding_value=padding_value),
        "label": torch.stack([item["label"] for item in items]),
        "time_label": torch.stack([item["time_label"] for item in items]),
        "last_time": torch.stack([item["last_time"] for item in items]),
        "poi_group": torch.stack([item["poi_group"] for item in items]),
        "user_group": torch.stack([item["user_group"] for item in items]),
        "time_group": torch.stack([item["time_group"] for item in items]),
        "group": torch.stack([item["group"] for item in items]),
        "session_idx": torch.stack([item["session_idx"] for item in items]),
        "history_seq": pad_sequence(
            [item["history_seq"] for item in items], batch_first=True,
            padding_value=padding_value),
        "history_time_seq": pad_sequence(
            [item["history_time_seq"] for item in items], batch_first=True,
            padding_value=padding_value),
        "history_len": torch.stack([item["history_len"] for item in items]),
    }


def collate_fn_4sq(batch, padding_value=-1):
    """Collate the two balanced task groups used by the original trainer."""
    mid_index = len(batch) // 2
    return [
        _collate_items(batch[:mid_index], padding_value),
        _collate_items(batch[mid_index:], padding_value),
    ]


def collate_fn_single(batch, padding_value=-1):
    """Collate every item once for deterministic validation/test."""
    return _collate_items(batch, padding_value)


class BalancedSampler(torch.utils.data.Sampler):
    def __init__(self, samples, batch_size):
        self.samples = samples
        self.batch_size = batch_size

    def __iter__(self):
        # Calculate the number of samples to draw from each group
        num_samples_per_group = self.batch_size//len(self.samples)
        indices = []
        num_iter=sum(len(group) for group in self.samples.values()) // self.batch_size
        for i in range(num_iter):
            for i, group_samples in enumerate(self.samples.values()):
                sampled_indices = random.sample(group_samples, min(num_samples_per_group, len(group_samples)))
                indices.extend(sampled_indices)
        return iter(indices)

    def __len__(self):
        # Sampler.__len__ must equal the number of indices yielded by
        # __iter__.  Returning the raw dataset size makes DataLoader round up
        # a phantom final batch whenever the total is not divisible by
        # batch_size, which ultimately raises StopIteration in the joint
        # multi-view trainer.  It also handles groups smaller than their
        # nominal per-batch quota exactly as __iter__ does.
        num_samples_per_group = self.batch_size // len(self.samples)
        num_iter = (
            sum(len(group) for group in self.samples.values())
            // self.batch_size
        )
        samples_per_iter = sum(
            min(num_samples_per_group, len(group))
            for group in self.samples.values()
        )
        return num_iter * samples_per_iter
