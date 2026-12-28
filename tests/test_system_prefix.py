"""Configured system prompts should appear once in each completion request."""

import copy
from types import SimpleNamespace

import pytest
from promptic import Promptic, State


class Recorder:
    def __init__(self):
        self.requests = []

    def __call__(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs["messages"]))
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="response"),
                    finish_reason="stop",
                )
            ]
        )


class CopyingState(State):
    def get_messages(self, prompt=None, limit=None):
        return copy.deepcopy(super().get_messages(prompt, limit))


@pytest.mark.parametrize("state_type", [State, CopyingState])
@pytest.mark.parametrize(
    "system",
    [
        "brief",
        ["one", "two"],
        [{"role": "system", "content": "one", "name": "named"}],
        [],
    ],
)
def test_single_prefix_and_history(state_type, system):
    state = state_type()
    recorder = Recorder()
    p = Promptic(system=system, state=state, create_completion_fn=recorder)
    expected = (
        [{"role": "system", "content": system}]
        if isinstance(system, str)
        else [
            {"role": "system", "content": item} if isinstance(item, str) else item
            for item in system
        ]
    )
    for i in range(4):
        assert p.message(f"question {i}") == "response"
        expected.append({"role": "user", "content": f"question {i}"})
        assert recorder.requests[-1] == expected
        expected.append({"role": "assistant", "content": "response"})
        assert state.get_messages() == expected


def test_custom_existing_history_is_preserved():
    state = State()
    preexisting = [
        {"role": "system", "content": "earlier independent instruction"},
        {"role": "user", "content": "earlier question"},
    ]
    for msg in preexisting:
        state.add_message(msg)
    recorder = Recorder()
    p = Promptic(system="current", state=state, create_completion_fn=recorder)
    p.message("hello")
    assert recorder.requests[-1] == (
        [{"role": "system", "content": "current"}]
        + preexisting
        + [{"role": "user", "content": "hello"}]
    )


def test_cached_prefix_when_prompt_count_exceeds_cache_slots():
    recorder = Recorder()
    texts = [str(i) + "x" * 300 for i in range(5)]
    p = Promptic(
        model="claude-local-mock",
        system=texts,
        memory=True,
        cache=True,
        create_completion_fn=recorder,
    )
    for i in range(3):
        p.message(f"question {i}")
        prefix = [m["content"] for m in recorder.requests[-1] if m["role"] == "system"]
        assert prefix == texts


def test_no_memory_has_one_configured_prompt_per_request():
    recorder = Recorder()
    p = Promptic(system="one", memory=False, create_completion_fn=recorder)
    for _ in range(3):
        p.message("question")
    assert all(
        messages
        == [
            {"role": "system", "content": "one"},
            {"role": "user", "content": "question"},
        ]
        for messages in recorder.requests
    )


def test_identical_preloaded_prefix_deduplicated_without_changing_state():
    recorder = Recorder()
    state = State()
    original = {"role": "system", "content": "same"}
    state.add_message(original)
    p = Promptic(system="same", state=state, create_completion_fn=recorder)
    p.message("question")
    assert recorder.requests[-1] == [
        original,
        {"role": "user", "content": "question"},
    ]
    assert state.get_messages()[0] is original


def test_changed_system_retains_distinct_prior_instruction():
    recorder = Recorder()
    p = Promptic(system="first", memory=True, create_completion_fn=recorder)
    p.message("question")
    p.system = "second"
    p.message("another")
    assert [m["content"] for m in recorder.requests[-1] if m["role"] == "system"] == [
        "second",
        "first",
    ]
