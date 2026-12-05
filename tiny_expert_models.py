# SPDX-License-Identifier: GPL-3.0-only
"""PyTorch network definitions for a master and two routed specialists."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from torch import nn


CONTROL = (
    "<pad>", "<master>", "<direct>", "<submodel_0>", "<submodel_1>",
    "<again>",
    "<private>", "<reply>", "<answer>", "<end>",
)
WORDS = tuple("""
0 1 10 11 12 2 3 4 5 6 7 8 9 am and answer are by bye can device find fine
good goodbye hello hi how i idle is later link me morning multiply my number
off offline on please power ready say see status tell thank thanks the there
times unknown welcome well what working you apple bird blue book chair cloud
coffee cup door dog fish flower garden green hat home lake leaf light moon
music night paper pencil phone rain red river road rock room shoe snow song
star street sun table tea train tree
""".split())
EDIT_TOKENS = ("<remove>", "</remove>", "<stash>", "</stash>")
VOCABULARY = CONTROL + WORDS + EDIT_TOKENS
TOKEN_ID = {token: i for i, token in enumerate(VOCABULARY)}

PLANS = {
    "<direct>": (),
    "<submodel_0>": ("submodel_0",),
    "<submodel_1>": ("submodel_1",),
}
PLAN_IDS = [TOKEN_ID[token] for token in PLANS]
ANSWER_IDS = [TOKEN_ID["<end>"], *(TOKEN_ID[word] for word in WORDS)]
AGAIN_ID = TOKEN_ID["<again>"]
GENERATION_IDS = ANSWER_IDS + [AGAIN_ID]
REMOVE_ID = TOKEN_ID["<remove>"]
STASH_ID = TOKEN_ID["<stash>"]
SPAN_END_IDS = {
    REMOVE_ID: TOKEN_ID["</remove>"],
    STASH_ID: TOKEN_ID["</stash>"],
}


def encode(text):
    """Translate a space-separated sequence of known tokens into IDs."""
    return [TOKEN_ID[token] for token in text.split()]


def stash_span(folder, tokens):
    """Write the complete span before publishing it in the stash folder."""
    folder.mkdir(parents=True, exist_ok=True)
    text = " ".join(VOCABULARY[token] for token in tokens)
    with TemporaryDirectory(dir=folder) as staging:
        path = Path(staging) / "span.txt"
        path.write_text(text + "\n", encoding="utf-8")
        path.replace(folder / f"span-{uuid4().hex}.txt")


class LanguageModel(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCABULARY), 32, padding_idx=TOKEN_ID["<pad>"])
        self.recurrent = nn.GRU(32, hidden_size, num_layers=2, batch_first=True)
        self.output = nn.Linear(hidden_size, len(VOCABULARY))

    def states(self, tokens):
        states, _ = self.recurrent(self.embedding(tokens))
        return states

    def forward(self, tokens):
        """Return one vector of vocabulary logits for each input token."""
        return self.output(self.states(tokens))


class ExpertSystem(nn.Module):
    """Master GRU with 64 units per layer, plus two 32-unit specialists."""

    def __init__(self):
        super().__init__()
        self.master = LanguageModel(64)
        self.specialists = nn.ModuleDict({
            "submodel_0": LanguageModel(32),
            "submodel_1": LanguageModel(32),
        })

    def forward(self, tokens):
        """Return the master's logits. Train specialists through .specialists."""
        return self.master(tokens)

    @torch.inference_mode()
    def generate(self, question, specialist_context=None, max_new_tokens=16, *, stash_folder=None):
        """Return (answer, replies) from trained weights and a tokenized question.

        The route can select one specialist, which receives the whole question.
        The optional specialist_context mapping adds private tokens by name.
        The model's route logits decide whether to call a specialist.

        An <again> token requests another pass without adding a word to the
        answer. It counts toward max_new_tokens.

        An edit span encloses temporary generated tokens. Closing it deletes
        the span and markers from the next input. A stash span also saves its
        contents to a file in stash_folder, when supplied. Edit tokens and
        their contents count toward max_new_tokens.
        """
        device = self.master.embedding.weight.device

        def next_logits(model, tokens):
            return model(torch.tensor([tokens], device=device))[0, -1]

        context = encode(question + " <master>")
        scores = next_logits(self.master, context)
        plan_id = PLAN_IDS[scores[PLAN_IDS].argmax().item()]
        context.append(plan_id)

        replies = {}
        for name in PLANS[VOCABULARY[plan_id]]:
            prompt = question
            if specialist_context and name in specialist_context:
                prompt += " <private> " + specialist_context[name]
            reply_id = next_logits(self.specialists[name], encode(prompt)).argmax().item()
            replies[name] = VOCABULARY[reply_id]

        if replies:
            context.extend(encode("<reply> " + " ".join(replies.values())))
        context.append(TOKEN_ID["<answer>"])

        folder = Path(stash_folder) if stash_folder is not None else None
        opening_ids = [REMOVE_ID] if folder is None else [REMOVE_ID, STASH_ID]
        answer = []
        span = None
        span_just_closed = False
        for _ in range(max_new_tokens):
            allowed = GENERATION_IDS
            if span is not None:
                allowed = GENERATION_IDS + [SPAN_END_IDS[span[1]]]
            elif not span_just_closed:
                allowed = GENERATION_IDS + opening_ids

            scores = next_logits(self.master, context)
            token_id = allowed[scores[allowed].argmax().item()]
            if token_id == TOKEN_ID["<end>"]:
                break

            if span is not None and token_id == SPAN_END_IDS[span[1]]:
                start, opening = span
                if opening == STASH_ID:
                    stash_span(folder, context[start + 1:])
                del context[start:]
                span = None
                # The restored input could otherwise open the same span again.
                span_just_closed = True
                continue

            span_just_closed = False
            if token_id in SPAN_END_IDS:
                span = (len(context), token_id)
            context.append(token_id)
            if span is None and token_id != AGAIN_ID:
                answer.append(VOCABULARY[token_id])
        return " ".join(answer), replies
