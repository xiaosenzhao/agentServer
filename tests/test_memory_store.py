from tests.conftest import MockStore


class TestMockStore:

    def test_save_and_load_session(self):
        store = MockStore()
        store.save_session("u1", "s1", ["msg1"], "summary", 3)
        data = store.load_session("u1", "s1")
        assert data["messages"] == ["msg1"]
        assert data["summary"] == "summary"
        assert data["turn_count"] == 3

    def test_load_missing_session(self):
        store = MockStore()
        data = store.load_session("u1", "nonexistent")
        assert data["messages"] == []
        assert data["turn_count"] == 0

    def test_list_sessions(self):
        store = MockStore()
        store.save_session("u1", "s1", [], "", 1)
        store.save_session("u1", "s2", [], "", 2)
        store.save_session("u2", "s3", [], "", 3)
        sessions = store.list_sessions("u1")
        assert len(sessions) == 2
        assert {s["session_id"] for s in sessions} == {"s1", "s2"}

    def test_delete_session(self):
        store = MockStore()
        store.save_session("u1", "s1", [], "", 1)
        assert store.delete_session("u1", "s1") is True
        assert store.delete_session("u1", "s1") is False

    def test_save_and_search_memory(self):
        store = MockStore()
        store.save_memory("u1", "likes data analysis")
        store.save_memory("u1", "focuses on ROI")
        results = store.search_memory("u1", "data")
        assert len(results) == 2
        assert results[0]["content"] == "likes data analysis"

    def test_search_memory_empty(self):
        store = MockStore()
        results = store.search_memory("u1", "anything")
        assert results == []

    def test_load_all_memories(self):
        store = MockStore()
        store.save_memory("u1", "mem1")
        store.save_memory("u1", "mem2")
        all_mems = store.load_all_memories("u1")
        assert len(all_mems) == 2

    def test_search_memory_top_k(self):
        store = MockStore()
        for i in range(10):
            store.save_memory("u1", f"memory {i}")
        results = store.search_memory("u1", "test", top_k=3)
        assert len(results) == 3
