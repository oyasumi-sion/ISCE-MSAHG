"""Batched DeepMove AttnAvgLongUser model for full-candidate ranking.

Upstream:
  https://github.com/vonfeng/DeepMove
  commit 6a969a430e177e87004ca39bea4adba93072bcad

The layer construction and computation follow ``TrajPreAttnAvgLongUser``.
Changes are limited to Python 3/device compatibility, padded mini-batches,
and one-label-per-query output for the shared next-POI protocol.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class DeepMove(nn.Module):
    def __init__(self, num_users, num_pois, loc_emb_size=100,
                 tim_emb_size=10, uid_emb_size=30, hidden_size=300,
                 dropout=0.2):
        super().__init__()
        self.num_pois = num_pois
        self.loc_padding_idx = num_pois
        self.tim_size = 48
        self.tim_padding_idx = self.tim_size
        self.hidden_size = hidden_size

        # Names mirror the upstream implementation.
        self.emb_loc = nn.Embedding(
            num_pois + 1, loc_emb_size, padding_idx=self.loc_padding_idx)
        self.emb_tim = nn.Embedding(
            self.tim_size + 1, tim_emb_size,
            padding_idx=self.tim_padding_idx)
        self.emb_uid = nn.Embedding(num_users, uid_emb_size)
        input_size = loc_emb_size + tim_emb_size
        self.fc_attn = nn.Linear(input_size, hidden_size)
        self.rnn = nn.LSTM(input_size, hidden_size, 1, batch_first=True)
        self.fc_final = nn.Linear(
            2 * hidden_size + uid_emb_size, num_pois)
        self.dropout = nn.Dropout(p=dropout)
        self._init_upstream_weights()

    def _init_upstream_weights(self):
        # Same policy as upstream ``init_weights``: Xavier input weights,
        # orthogonal recurrent weights, and every bias set to zero.
        for name, parameter in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(parameter.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(parameter.data)
            elif "bias" in name:
                nn.init.constant_(parameter.data, 0)

    def _safe_tokens(self, locations, times):
        locations = locations.long()
        safe_locations = locations.masked_fill(
            (locations < 0) | (locations >= self.num_pois),
            self.loc_padding_idx)
        times = times.long()
        safe_times = torch.remainder(times.clamp_min(0), self.tim_size)
        safe_times = safe_times.masked_fill(times < 0, self.tim_padding_idx)
        return safe_locations, safe_times

    def _current_state(self, locations, times, lengths):
        locations, times = self._safe_tokens(locations, times)
        embedded = torch.cat(
            [self.emb_loc(locations), self.emb_tim(times)], dim=-1)
        embedded = self.dropout(embedded)
        safe_lengths = lengths.long().clamp(min=1, max=locations.size(1))
        packed = pack_padded_sequence(
            embedded, safe_lengths.cpu(), batch_first=True,
            enforce_sorted=False)
        packed_outputs, _ = self.rnn(packed)
        outputs, _ = pad_packed_sequence(
            packed_outputs, batch_first=True,
            total_length=locations.size(1))
        rows = torch.arange(outputs.size(0), device=outputs.device)
        state = outputs[rows, safe_lengths.to(outputs.device) - 1]
        return state * (lengths > 0).to(state.dtype).unsqueeze(1)

    def _history_context(self, query, locations, times, lengths):
        """Upstream avg-history: mean POI embeddings within each time bin."""
        locations, times = self._safe_tokens(locations, times)
        loc_embeddings = self.emb_loc(locations)
        tim_embeddings = self.emb_tim(times)
        contexts = []
        for row in range(query.size(0)):
            length = int(lengths[row].item())
            if length <= 0:
                contexts.append(query.new_zeros(self.hidden_size))
                continue
            row_times = times[row, :length]
            row_locations = loc_embeddings[row, :length]
            row_time_embeddings = tim_embeddings[row, :length]
            history_vectors = []
            # Upstream sorts history by the discrete time code and then
            # averages locations sharing a code.
            for time_code in torch.unique(row_times, sorted=True):
                mask = row_times == time_code
                mean_location = row_locations[mask].mean(dim=0)
                time_embedding = row_time_embeddings[mask][0]
                history_vectors.append(torch.cat(
                    [mean_location, time_embedding], dim=0))
            history = torch.tanh(
                self.fc_attn(torch.stack(history_vectors, dim=0)))
            attention = torch.softmax(history @ query[row], dim=0)
            contexts.append(attention @ history)
        return torch.stack(contexts, dim=0)

    def forward(self, dataset, batch, task_idx=None):
        current = self._current_state(
            batch["user_seq"], batch["time_seq"],
            batch["user_seq_len"])
        history = self._history_context(
            current, batch["history_seq"], batch["history_time_seq"],
            batch["history_len"])
        user = self.emb_uid(batch["user_idx"].long())
        logits = self.fc_final(self.dropout(
            torch.cat([current, history, user], dim=1)))
        scores = F.log_softmax(logits, dim=1)
        zero = scores.new_zeros(())
        return scores, zero, zero

    def reference_one(self, batch, row):
        """Slow scalar form used only by the parity regression test."""
        length = int(batch["user_seq_len"][row].item())
        locations = batch["user_seq"][row, :length].view(1, -1)
        times = batch["time_seq"][row, :length].view(1, -1)
        locations, times = self._safe_tokens(locations, times)
        embedded = torch.cat(
            [self.emb_loc(locations), self.emb_tim(times)], dim=2)
        output, _ = self.rnn(self.dropout(embedded))
        current = output[0, -1]

        history_length = int(batch["history_len"][row].item())
        if history_length:
            history_locations = batch["history_seq"][
                row, :history_length].view(-1, 1)
            history_times = batch["history_time_seq"][
                row, :history_length].view(-1, 1)
            history_locations, history_times = self._safe_tokens(
                history_locations, history_times)
            loc_emb = self.emb_loc(history_locations).squeeze(1)
            tim_emb = self.emb_tim(history_times).squeeze(1)
            vectors = []
            for time_code in torch.unique(history_times, sorted=True):
                mask = history_times.squeeze(1) == time_code
                vectors.append(torch.cat(
                    [loc_emb[mask].mean(0), tim_emb[mask][0]], dim=0))
            encoded_history = torch.tanh(
                self.fc_attn(torch.stack(vectors)))
            weights = torch.softmax(encoded_history @ current, dim=0)
            context = weights @ encoded_history
        else:
            context = current.new_zeros(self.hidden_size)
        user = self.emb_uid(batch["user_idx"][row].long())
        logits = self.fc_final(self.dropout(torch.cat(
            [current, context, user], dim=0)))
        return F.log_softmax(logits, dim=0)
