import json

from langchain_core.messages import HumanMessage

from agent.core.intent import create_intent_classifier, INTENT_TO_WORKER
from tests.conftest import MockLLM


class TestIntentClassifier:

    def test_parse_valid_json(self):
        response_json = json.dumps({
            "intents": ["data_query"],
            "complexity": "simple",
            "summary": "查询ROI",
        })
        llm = MockLLM(responses=[response_json])
        classifier = create_intent_classifier(llm)

        state = {"messages": [HumanMessage(content="查询上周ROI")]}
        result = classifier(state)

        assert result["intents"]["intents"] == ["data_query"]
        assert result["intents"]["complexity"] == "simple"

    def test_parse_json_in_code_block(self):
        response = '```json\n{"intents": ["strategy"], "complexity": "composite", "summary": "test"}\n```'
        llm = MockLLM(responses=[response])
        classifier = create_intent_classifier(llm)

        state = {"messages": [HumanMessage(content="分析投放策略")]}
        result = classifier(state)

        assert result["intents"]["intents"] == ["strategy"]

    def test_fallback_on_invalid_json(self):
        llm = MockLLM(responses=["this is not json"])
        classifier = create_intent_classifier(llm)

        state = {"messages": [HumanMessage(content="hello")]}
        result = classifier(state)

        assert result["intents"]["intents"] == ["general"]
        assert result["intents"]["complexity"] == "simple"

    def test_with_prompt_manager(self, prompt_manager):
        response_json = json.dumps({
            "intents": ["general"],
            "complexity": "simple",
            "summary": "hi",
        })
        llm = MockLLM(responses=[response_json])
        classifier = create_intent_classifier(llm, prompt_manager)

        state = {"messages": [HumanMessage(content="hi")]}
        result = classifier(state)
        assert "intents" in result


class TestIntentToWorker:

    def test_data_query(self):
        assert INTENT_TO_WORKER["data_query"] == "data"

    def test_general(self):
        assert INTENT_TO_WORKER["general"] == "general"

    def test_strategy(self):
        assert INTENT_TO_WORKER["strategy"] == "strategy"
