from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.config import ContextConfig
from agent.context.manager import ContextManager


class TestSplitIntoTurns:

    def test_empty(self):
        turns = ContextManager._split_into_turns([])
        assert turns == []

    def test_single_turn(self):
        msgs = [HumanMessage(content="hi"), AIMessage(content="hello")]
        turns = ContextManager._split_into_turns(msgs)
        assert len(turns) == 1
        assert len(turns[0]) == 2

    def test_multi_turn(self):
        msgs = [
            HumanMessage(content="q1"), AIMessage(content="a1"),
            HumanMessage(content="q2"), AIMessage(content="a2"),
            HumanMessage(content="q3"), AIMessage(content="a3"),
        ]
        turns = ContextManager._split_into_turns(msgs)
        assert len(turns) == 3


class TestGetRecentMessages:

    def test_within_window(self, mock_store):
        ctx = ContextManager(ContextConfig(window_size=5), "", mock_store)
        msgs = [HumanMessage(content="q1"), AIMessage(content="a1")]
        result = ctx._get_recent_messages(msgs)
        assert len(result) == 2

    def test_exceeds_window(self, mock_store):
        ctx = ContextManager(ContextConfig(window_size=2), "", mock_store)
        msgs = [
            HumanMessage(content="q1"), AIMessage(content="a1"),
            HumanMessage(content="q2"), AIMessage(content="a2"),
            HumanMessage(content="q3"), AIMessage(content="a3"),
        ]
        result = ctx._get_recent_messages(msgs)
        assert len(result) == 4  # 2 turns * 2 messages


class TestNeedsSummary:

    def test_within_window(self, mock_store):
        ctx = ContextManager(ContextConfig(window_size=5), "", mock_store)
        msgs = [HumanMessage(content="q1"), AIMessage(content="a1")]
        assert ctx.needs_summary(msgs) is False

    def test_exceeds_window(self, mock_store):
        ctx = ContextManager(ContextConfig(window_size=2), "", mock_store)
        msgs = [
            HumanMessage(content="q1"), AIMessage(content="a1"),
            HumanMessage(content="q2"), AIMessage(content="a2"),
            HumanMessage(content="q3"), AIMessage(content="a3"),
        ]
        assert ctx.needs_summary(msgs) is True


class TestPrepareMessages:

    def test_adds_system_prompt(self, mock_store):
        ctx = ContextManager(ContextConfig(window_size=10), "You are helpful.", mock_store)
        msgs = [HumanMessage(content="hi")]
        result = ctx.prepare_messages(msgs, "")
        assert isinstance(result[0], SystemMessage)
        assert result[0].content == "You are helpful."

    def test_adds_summary(self, mock_store):
        ctx = ContextManager(ContextConfig(window_size=10), "sys", mock_store)
        msgs = [HumanMessage(content="hi")]
        result = ctx.prepare_messages(msgs, "previous summary text")
        summaries = [m for m in result if isinstance(m, SystemMessage) and "摘要" in m.content]
        assert len(summaries) == 1

    def test_injects_memory(self, mock_store):
        mock_store.save_memory("user1", "likes ROI analysis")
        ctx = ContextManager(ContextConfig(window_size=10, memory_top_k=3), "sys", mock_store)
        msgs = [HumanMessage(content="hi")]
        result = ctx.prepare_messages(msgs, "", user_id="user1")
        memory_msgs = [m for m in result if isinstance(m, SystemMessage) and "记忆" in m.content]
        assert len(memory_msgs) == 1
        assert "ROI" in memory_msgs[0].content

    def test_no_system_prompt(self, mock_store):
        ctx = ContextManager(ContextConfig(window_size=10), "", mock_store)
        msgs = [HumanMessage(content="hi")]
        result = ctx.prepare_messages(msgs, "")
        assert result[0].content == "hi"


class TestMessagesToText:

    def test_basic(self):
        msgs = [
            HumanMessage(content="q1"),
            AIMessage(content="a1"),
        ]
        text = ContextManager._messages_to_text(msgs)
        assert "用户: q1" in text
        assert "助手: a1" in text

    def test_multimodal_message(self):
        msgs = [
            HumanMessage(content=[
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:..."}},
            ]),
        ]
        text = ContextManager._messages_to_text(msgs)
        assert "[附图片]" in text
