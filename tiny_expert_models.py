# SPDX-License-Identifier: GPL-3.0-only
"""PyTorch network definitions for a master and two routed specialists."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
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
EDIT_TOKENS = (
    "<remove>", "</remove>", "<stash>", "</stash>",
    "<stash_body>", "<folder>", "</folder>",
)
VOCABULARY = CONTROL + WORDS + EDIT_TOKENS
TOKEN_ID = {token: i for i, token in enumerate(VOCABULARY)}

CALL_TARGETS = {
    TOKEN_ID["<submodel_0>"]: "submodel_0",
    TOKEN_ID["<submodel_1>"]: "submodel_1",
}
DIRECT_ID = TOKEN_ID["<direct>"]
START_ANSWER_ID = TOKEN_ID["<answer>"]
REPLY_ID = TOKEN_ID["<reply>"]
ANSWER_IDS = [TOKEN_ID["<end>"], *(TOKEN_ID[word] for word in WORDS)]
AGAIN_ID = TOKEN_ID["<again>"]
GENERATION_IDS = ANSWER_IDS + [AGAIN_ID]
REMOVE_ID = TOKEN_ID["<remove>"]
STASH_ID = TOKEN_ID["<stash>"]
STASH_BODY_ID = TOKEN_ID["<stash_body>"]
FOLDER_ID = TOKEN_ID["<folder>"]
FOLDER_END_ID = TOKEN_ID["</folder>"]
SPAN_END_IDS = {
    REMOVE_ID: TOKEN_ID["</remove>"],
    STASH_ID: TOKEN_ID["</stash>"],
}


def encode(text):
    """Translate a space-separated sequence of known tokens into IDs."""
    return [TOKEN_ID[token] for token in text.split()]


def stash_span(folder, label, tokens):
    """Save the span under a subfolder derived from its word-token label."""
    name = "-".join(VOCABULARY[token] for token in label)
    if len(name) > 120:
        suffix = sha256(name.encode("utf-8")).hexdigest()[:16]
        name = f"{name[:100]}-{suffix}"
    folder = folder / name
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
    def generate(self, question, specialist_context=None, max_new_tokens=16, *,
                 stash_folder=None, allow_direct=False):
        """Return (answer, replies) from trained weights and a tokenized question.

        Each selected specialist starts immediately. The master can select
        another specialist or start the answer. The runtime collects replies
        in call order before answer generation. Set allow_direct to permit
        answering without first calling a specialist. Each receives the whole
        question and any private tokens supplied in specialist_context.

        An <again> token requests another pass without adding a word to the
        answer. It counts toward max_new_tokens.

        <remove> text </remove> drops the span from the next input.
        <stash> label <stash_body> text </stash> saves the text under the label
        in stash_folder and leaves <folder> label </folder> in the next input.
        Edit tokens and their contents count toward max_new_tokens.
        """
        def next_logits(model, tokens):
            device = model.embedding.weight.device
            return model(torch.tensor([tokens], device=device))[0, -1]

        @torch.inference_mode()
        def specialist_reply(name):
            prompt = question
            if specialist_context and name in specialist_context:
                prompt += " <private> " + specialist_context[name]
            return next_logits(self.specialists[name], encode(prompt)).argmax().item()

        context = encode(question + " <master>")
        remaining = list(CALL_TARGETS)
        pending = {}
        replies = {}
        with ThreadPoolExecutor(max_workers=len(remaining)) as executor:
            while remaining:
                allowed = remaining.copy()
                if pending:
                    allowed.append(START_ANSWER_ID)
                elif allow_direct:
                    allowed.append(DIRECT_ID)
                scores = next_logits(self.master, context)
                call_id = allowed[scores[allowed].argmax().item()]
                if call_id == START_ANSWER_ID:
                    break
                context.append(call_id)
                if call_id == DIRECT_ID:
                    break
                remaining.remove(call_id)
                pending[call_id] = executor.submit(specialist_reply, CALL_TARGETS[call_id])

            if pending:
                context.append(REPLY_ID)
            for call_id, future in pending.items():
                reply_id = future.result()
                context.extend((call_id, reply_id))
                replies[CALL_TARGETS[call_id]] = VOCABULARY[reply_id]
        context.append(START_ANSWER_ID)

        folder = Path(stash_folder) if stash_folder is not None else None
        opening_ids = [REMOVE_ID] if folder is None else [REMOVE_ID, STASH_ID]
        answer = []
        span = None
        stash_body_start = None
        span_just_removed = False
        for _ in range(max_new_tokens):
            allowed = GENERATION_IDS
            if span is not None:
                start, opening = span
                if opening == STASH_ID and stash_body_start is None:
                    allowed = ANSWER_IDS
                    if len(context) > start + 1:
                        allowed = ANSWER_IDS + [STASH_BODY_ID]
                else:
                    allowed = GENERATION_IDS + [SPAN_END_IDS[opening]]
            elif not span_just_removed:
                allowed = GENERATION_IDS + opening_ids

            scores = next_logits(self.master, context)
            token_id = allowed[scores[allowed].argmax().item()]
            if token_id == TOKEN_ID["<end>"]:
                break

            if span is not None and token_id == SPAN_END_IDS[span[1]]:
                start, opening = span
                if opening == STASH_ID:
                    label = context[start + 1:stash_body_start - 1]
                    stash_span(folder, label, context[stash_body_start:])
                    context[start:] = [FOLDER_ID, *label, FOLDER_END_ID]
                    stash_body_start = None
                else:
                    del context[start:]
                    # The restored input could otherwise open the same span again.
                    span_just_removed = True
                span = None
                continue

            span_just_removed = False
            if token_id in SPAN_END_IDS:
                span = (len(context), token_id)
            elif token_id == STASH_BODY_ID:
                stash_body_start = len(context) + 1
            context.append(token_id)
            if span is None and token_id != AGAIN_ID:
                answer.append(VOCABULARY[token_id])
        return " ".join(answer), replies
