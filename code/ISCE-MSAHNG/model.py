"""ISCE-MSAHG v2: individual state, soft scenes, and global graph fusion.

The state tower can be initialised from a validation-selected lightweight
state encoder. MSAHG supplies the
global multi-scene prior; soft scene routing and low-rank adapters make that
prior conditional on the current user's evolving trajectory.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ISCEMSAHGV2(nn.Module):
    def __init__(self, backbone, num_users, num_pois, poi_dim=64, time_dim=16,
                 hidden_dim=128, user_dim=32, num_scenes=8,
                 adapter_rank=16, dropout=0.2, scene_temperature=0.25,
                 anchor_weight=0.35, graph_weight=0.12,
                 use_scenes=True, use_graph=True,
                 scene_init_scale=0.0):
        super().__init__()
        self.backbone = backbone
        self.num_pois = num_pois
        self.num_scenes = num_scenes
        self.use_scenes = use_scenes
        self.use_graph = use_graph
        self.poi_padding_idx = num_pois
        self.time_padding_idx = 96
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)

        # Names and shapes match IndividualStateEncoder for initialisation.
        self.poi_embedding = nn.Embedding(
            num_pois + 1, poi_dim, padding_idx=num_pois)
        self.time_embedding = nn.Embedding(
            self.time_padding_idx + 1, time_dim,
            padding_idx=self.time_padding_idx)
        self.user_embedding = nn.Embedding(num_users, user_dim)
        token_dim = poi_dim + time_dim
        self.current_gru = nn.GRU(token_dim, hidden_dim, batch_first=True)
        self.history_gru = nn.GRU(token_dim, hidden_dim, batch_first=True)
        self.attention_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.fusion = nn.Sequential(
            nn.Linear(2 * hidden_dim + user_dim, hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(hidden_dim))
        self.output = nn.Linear(hidden_dim, num_pois)

        # Eight anchors correspond to the backbone's 2x2x2 scene partition,
        # while learned routing allows continuous and time-varying membership.
        self.scene_prototypes = nn.Parameter(
            torch.empty(num_scenes, hidden_dim))
        nn.init.xavier_uniform_(self.scene_prototypes)
        self.scene_log_temperature = nn.Parameter(torch.tensor(
            math.log(scene_temperature), dtype=torch.float32))
        self.route_gate = nn.Linear(2 * hidden_dim, 1)
        nn.init.zeros_(self.route_gate.weight)
        nn.init.constant_(self.route_gate.bias, math.log(
            (1.0 - anchor_weight) / max(anchor_weight, 1e-6)))
        self.scene_context = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.eye_(self.scene_context.weight)
        with torch.no_grad():
            self.scene_context.weight.mul_(scene_init_scale)
        self.context_gate = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.context_gate.weight)
        nn.init.constant_(self.context_gate.bias, -1.0)

        # Parameter-efficient scene experts: the selected mixture modulates a
        # shared rank-r adapter rather than instantiating K full classifiers.
        self.adapter_down = nn.Linear(hidden_dim, adapter_rank, bias=False)
        self.scene_coefficients = nn.Parameter(
            torch.zeros(num_scenes, adapter_rank))
        if scene_init_scale > 0:
            nn.init.normal_(
                self.scene_coefficients, std=scene_init_scale)
        self.adapter_out = nn.Linear(adapter_rank, num_pois, bias=False)
        nn.init.normal_(self.adapter_out.weight, std=0.01)

        # A sample-specific gate fuses the global graph prior.  It starts near
        # the supplied graph weight, keeping the strong state checkpoint safe.
        graph_weight = min(max(graph_weight, 1e-4), 1.0 - 1e-4)
        # Scene membership explicitly controls how much global structure is
        # useful for this particular query, rather than acting only as an
        # additive representation residual.
        self.graph_gate = nn.Linear(hidden_dim + 2 + num_scenes, 1)
        nn.init.zeros_(self.graph_gate.weight)
        nn.init.constant_(self.graph_gate.bias, math.log(
            graph_weight / (1.0 - graph_weight)))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def trainable_parameter_count(self):
        return sum(
            parameter.numel() for parameter in self.parameters()
            if parameter.requires_grad)

    def _tokens(self, pois, times):
        safe_pois = pois.long().masked_fill(pois < 0, self.poi_padding_idx)
        times = times.long()
        invalid = (times < 0) | (times >= self.time_padding_idx)
        safe_times = times.masked_fill(invalid, self.time_padding_idx)
        return torch.cat([
            self.poi_embedding(safe_pois), self.time_embedding(safe_times)],
            dim=-1)

    @staticmethod
    def _last_valid(outputs, lengths):
        safe = lengths.long().clamp(min=1, max=outputs.size(1))
        rows = torch.arange(outputs.size(0), device=outputs.device)
        result = outputs[rows, safe - 1]
        return result * (lengths > 0).to(result.dtype).unsqueeze(1)

    def encode_state(self, batch):
        current_tokens = self._tokens(batch["user_seq"], batch["time_seq"])
        current_outputs, _ = self.current_gru(current_tokens)
        current = self._last_valid(current_outputs, batch["user_seq_len"])

        history_tokens = self._tokens(
            batch["history_seq"], batch["history_time_seq"])
        history_outputs, _ = self.history_gru(history_tokens)
        history_len = batch["history_len"].long()
        positions = torch.arange(
            history_outputs.size(1), device=history_outputs.device).unsqueeze(0)
        valid = positions < history_len.unsqueeze(1)
        attention = torch.bmm(
            history_outputs,
            self.attention_query(current).unsqueeze(2)).squeeze(2)
        attention = attention.masked_fill(~valid, -1e9)
        weights = torch.softmax(attention, dim=1) * valid.to(attention.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        history = torch.bmm(weights.unsqueeze(1), history_outputs).squeeze(1)
        user = self.user_embedding(batch["user_idx"].long())
        return self.fusion(torch.cat([current, history, user], dim=1))

    def route_scenes(self, state, batch):
        learned = torch.softmax(
            F.normalize(state, dim=1)
            @ F.normalize(self.scene_prototypes, dim=1).T
            / self.scene_log_temperature.exp().clamp(0.04, 1.0), dim=1)
        anchor_index = (
            batch["user_group"].long() * 4
            + batch["time_group"].long() * 2
            + batch["poi_group"].long())
        anchor = F.one_hot(
            anchor_index, num_classes=self.num_scenes).to(state.dtype)
        anchor_context = anchor @ self.scene_prototypes
        learned_weight = torch.sigmoid(self.route_gate(
            torch.cat([state, anchor_context], dim=1)))
        return (1.0 - learned_weight) * anchor + learned_weight * learned

    @staticmethod
    def _standardise(scores):
        return (scores - scores.mean(dim=1, keepdim=True)) / (
            scores.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5))

    def forward(self, dataset, batch, task_idx=None):
        self.backbone.eval()
        with torch.no_grad():
            graph_scores, _, _ = self.backbone(dataset, batch, task_idx)

        base_state = self.encode_state(batch)
        membership = self.route_scenes(base_state, batch)
        context = membership @ self.scene_prototypes
        if self.use_scenes:
            state = base_state + torch.sigmoid(
                self.context_gate(base_state)) * self.scene_context(context)
        else:
            state = base_state
        state_scores = self.output(state)

        if self.use_scenes:
            adapter_code = self.adapter_down(state)
            adapter_code = adapter_code * (
                membership @ self.scene_coefficients)
            state_scores = state_scores + self.adapter_out(adapter_code)

        graph_z = self._standardise(graph_scores)
        state_scale = state_scores.std(
            dim=1, keepdim=True, unbiased=False).detach().clamp_min(0.1)
        top2 = torch.topk(graph_z, k=2, dim=1).values
        graph_features = torch.stack(
            [top2[:, 0], top2[:, 0] - top2[:, 1]], dim=1)
        gate_membership = (membership if self.use_scenes
                           else torch.zeros_like(membership))
        if self.use_graph:
            graph_weight = torch.sigmoid(self.graph_gate(
                torch.cat([state, graph_features, gate_membership], dim=1)))
        else:
            graph_weight = state.new_zeros((state.size(0), 1))
        scores = ((1.0 - graph_weight) * state_scores
                  + graph_weight * graph_z * state_scale)
        self.last_diagnostics = {
            "membership": membership.detach(),
            "graph_weight": graph_weight.detach(),
        }
        return scores, state_scores, graph_scores.detach()

    def load_state_checkpoint(self, checkpoint):
        source = checkpoint.get("model_dict", checkpoint)
        own = self.state_dict()
        compatible = {
            key: value for key, value in source.items()
            if key in own and own[key].shape == value.shape
        }
        missing, unexpected = self.load_state_dict(compatible, strict=False)
        return len(compatible), missing, unexpected
