"""Lightweight individual-state encoder used to initialise ISCE-MSAHG."""

import torch
import torch.nn as nn


class IndividualStateEncoder(nn.Module):
    def __init__(self, num_users, num_pois, poi_dim=64, time_dim=16,
                 hidden_dim=128, user_dim=32, dropout=0.2):
        super().__init__()
        self.num_pois = num_pois
        self.poi_padding_idx = num_pois
        self.time_padding_idx = 96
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

    def _tokens(self, pois, times):
        safe_pois = pois.long().masked_fill(pois < 0, self.poi_padding_idx)
        times = times.long()
        invalid_time = (times < 0) | (times >= self.time_padding_idx)
        safe_times = times.masked_fill(invalid_time, self.time_padding_idx)
        return torch.cat([
            self.poi_embedding(safe_pois), self.time_embedding(safe_times)],
            dim=-1)

    @staticmethod
    def _last_valid(outputs, lengths):
        safe = lengths.long().clamp(min=1, max=outputs.size(1))
        rows = torch.arange(outputs.size(0), device=outputs.device)
        state = outputs[rows, safe - 1]
        return state * (lengths > 0).to(state.dtype).unsqueeze(1)

    def forward(self, dataset, batch, task_idx=None):
        current_tokens = self._tokens(batch["user_seq"], batch["time_seq"])
        current_outputs, _ = self.current_gru(current_tokens)
        current = self._last_valid(
            current_outputs, batch["user_seq_len"])

        history_tokens = self._tokens(
            batch["history_seq"], batch["history_time_seq"])
        history_outputs, _ = self.history_gru(history_tokens)
        history_len = batch["history_len"].long()
        positions = torch.arange(
            history_outputs.size(1), device=history_outputs.device).unsqueeze(0)
        valid = positions < history_len.unsqueeze(1)
        logits = torch.bmm(
            history_outputs,
            self.attention_query(current).unsqueeze(2)).squeeze(2)
        logits = logits.masked_fill(~valid, -1e9)
        # Softmax over an all-masked row is finite with -1e9 but would create
        # a uniform, artificial context.  Explicitly zero such rows.
        weights = torch.softmax(logits, dim=1) * valid.to(logits.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        history = torch.bmm(
            weights.unsqueeze(1), history_outputs).squeeze(1)

        user = self.user_embedding(batch["user_idx"].long())
        state = self.fusion(torch.cat([current, history, user], dim=1))
        scores = self.output(state)
        zero = torch.zeros((), device=scores.device)
        return scores, zero, zero
