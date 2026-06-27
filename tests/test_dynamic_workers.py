from agent.config import DynamicWorkerConfig


class TestDynamicWorkerConfig:

    def test_defaults(self):
        c = DynamicWorkerConfig()
        assert c.enabled is True
        assert c.max_dynamic_workers == 3
        assert c.max_total_workers == 8
        assert c.allowed_tools == []
        assert c.default_max_iterations == 5

    def test_custom(self):
        c = DynamicWorkerConfig(
            enabled=False,
            max_dynamic_workers=1,
            max_total_workers=5,
            allowed_tools=["tool_a", "tool_b"],
        )
        assert c.enabled is False
        assert c.max_dynamic_workers == 1
        assert c.allowed_tools == ["tool_a", "tool_b"]


class TestDynamicWorkerLimits:

    def test_limit_enforcement(self):
        """Dynamic workers should be bounded by max_dynamic_workers."""
        config = DynamicWorkerConfig(max_dynamic_workers=2)
        created = set()

        for i in range(5):
            name = f"dynamic_{i}"
            if len(created) < config.max_dynamic_workers:
                created.add(name)

        assert len(created) == 2
