import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from openwebui_mcp.client import OpenWebUIClient


@pytest.mark.asyncio
async def test_get_model_uses_query_parameter_for_slash_safe_id() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(return_value={"id": "provider/model"})

    await client.get_model("provider/model", "token")

    client.get.assert_awaited_once_with("/api/v1/models/model?id=provider%2Fmodel", "token")


@pytest.mark.asyncio
async def test_get_model_connections_redacts_provider_credentials() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(
        return_value={
            "openai.api_base_urls": ["https://api.example/v1"],
            "openai.api_keys": ["must-not-escape"],
            "openai.api_configs": {
                "0": {
                    "enable": True,
                    "model_ids": ["model-a"],
                    "prefix_id": "provider",
                    "provider": "openai",
                    "extra_secret": "also-redacted",
                }
            },
        }
    )

    result = await client.get_model_connections("token")

    assert result == {
        "connections": [
            {
                "connection_index": 0,
                "base_url": "https://api.example/v1",
                "enabled": True,
                "model_ids": ["model-a"],
                "prefix_id": "provider",
                "provider": "openai",
            }
        ]
    }
    assert "must-not-escape" not in str(result)
    assert "also-redacted" not in str(result)
    client.get.assert_awaited_once_with("/api/v1/configs/export", "token")


@pytest.mark.asyncio
async def test_set_connection_model_ids_preserves_secrets_and_other_settings() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    before = {
        "openai.enable": True,
        "openai.api_base_urls": ["https://api.example/v1", "https://other.example/v1"],
        "openai.api_keys": ["secret-one", "secret-two"],
        "openai.api_configs": {
            "0": {"enable": True, "model_ids": ["old-model"], "prefix_id": "one"},
            "1": {"enable": True, "model_ids": ["keep-model"], "prefix_id": "two"},
        },
    }
    after = {
        **before,
        "openai.api_configs": {
            "0": {"enable": True, "model_ids": ["new-model"], "prefix_id": "one"},
            "1": {"enable": True, "model_ids": ["keep-model"], "prefix_id": "two"},
        },
    }
    client.get = AsyncMock(side_effect=[before, after])
    client.post = AsyncMock(return_value={"OPENAI_API_KEYS": ["must-not-escape"]})

    result = await client.set_connection_model_ids(
        0,
        "https://api.example/v1",
        ["old-model"],
        ["new-model"],
        "token",
    )

    posted = client.post.await_args.kwargs["json"]
    assert set(posted) == {"config"}
    assert set(posted["config"]) == {"openai.api_configs"}
    assert posted["config"]["openai.api_configs"]["0"]["model_ids"] == ["new-model"]
    assert posted["config"]["openai.api_configs"]["1"] == before["openai.api_configs"]["1"]
    assert "secret-one" not in str(result)
    assert "must-not-escape" not in str(result)
    assert result["changed"] is True
    assert client.post.await_args.args == ("/api/v1/configs/import", "token")
    assert client.get.await_count == 2


@pytest.mark.asyncio
async def test_set_connection_model_ids_rejects_stale_target_before_write() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(
        return_value={
            "openai.api_base_urls": ["https://api.example/v1"],
            "openai.api_keys": ["secret"],
            "openai.api_configs": {"0": {"model_ids": ["changed"]}},
        }
    )
    client.post = AsyncMock()

    with pytest.raises(ValueError, match="Model IDs changed"):
        await client.set_connection_model_ids(
            0, "https://api.example/v1", ["old"], ["new"], "token"
        )

    client.post.assert_not_awaited()


@pytest.mark.asyncio
async def test_hide_unregistered_base_model_creates_visibility_override() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(return_value=None)
    client.get = AsyncMock(return_value={"data": [{"id": "gpt-new", "name": "GPT New"}]})
    client.post = AsyncMock(return_value={"id": "gpt-new", "is_active": True})

    result = await client.set_model_visibility("gpt-new", visible=False, api_key="token")

    assert client.post.await_args.args == ("/api/v1/models/create", "token")
    assert client.post.await_args.kwargs["json"] == {
        "id": "gpt-new",
        "name": "GPT New",
        "base_model_id": None,
        "meta": {"hidden": True},
        "params": {},
        "access_grants": [],
        "is_active": True,
    }
    assert result == {
        "id": "gpt-new",
        "name": "GPT New",
        "visible": False,
        "enabled": True,
        "changed": True,
    }


@pytest.mark.asyncio
async def test_set_model_visibility_preserves_existing_fields() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(
        return_value={
            "id": "custom-model",
            "name": "Curated model",
            "base_model_id": "gpt-5",
            "meta": {"hidden": False, "description": "Keep me"},
            "params": {"system": "Existing prompt", "temperature": 0.4},
            "access_grants": [{"principal_type": "group", "principal_id": "team"}],
            "is_active": True,
        }
    )
    client.post = AsyncMock(return_value={"id": "custom-model"})

    result = await client.set_model_visibility("custom-model", visible=False, api_key="token")

    payload = client.post.await_args.kwargs["json"]
    assert payload["meta"] == {"hidden": True, "description": "Keep me"}
    assert payload["params"] == {"system": "Existing prompt", "temperature": 0.4}
    assert payload["access_grants"] == [{"principal_type": "group", "principal_id": "team"}]
    assert payload["is_active"] is True
    assert result["visible"] is False


@pytest.mark.asyncio
async def test_disable_unregistered_base_model_creates_inactive_override() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(return_value=None)
    client.get = AsyncMock(return_value={"data": [{"id": "gpt-new", "name": "GPT New"}]})
    client.post = AsyncMock(return_value={"id": "gpt-new", "is_active": False})

    result = await client.set_model_enabled("gpt-new", enabled=False, api_key="token")

    assert client.post.await_args.args == ("/api/v1/models/create", "token")
    assert client.post.await_args.kwargs["json"]["is_active"] is False
    assert result["enabled"] is False
    assert result["visible"] is True


@pytest.mark.asyncio
async def test_list_models_normalizes_user_scoped_response_and_classifies_custom_models() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(
        side_effect=[
            {
                "data": [
                    {
                        "id": "custom-helper",
                        "name": "Custom Helper",
                        "owned_by": "openai",
                        "urlIdx": 2,
                        "is_active": False,
                        "ignored": "field",
                    },
                    {
                        "id": "ollama/llama3",
                        "name": "Llama 3",
                        "owned_by": "ollama",
                        "connection_id": "ollama-prod",
                    },
                ]
            },
            {"items": [{"id": "custom-helper"}], "total": 1},
        ]
    )

    result = await client.list_models(api_key="token")

    assert result == {
        "data": [
            {
                "id": "custom-helper",
                "name": "Custom Helper",
                "kind": "custom",
                "provider": "openai",
                "connection_id": 2,
                "is_active": False,
            },
            {
                "id": "ollama/llama3",
                "name": "Llama 3",
                "kind": "base",
                "provider": "ollama",
                "connection_id": "ollama-prod",
                "is_active": True,
            },
        ]
    }
    assert [call.args for call in client.get.await_args_list] == [
        ("/api/models", "token"),
        ("/api/v1/models/list?page=1", "token"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"kind": "custom"}, ["custom-helper"]),
        ({"kind": "base"}, ["ollama/llama3"]),
        ({"provider": "ollama"}, ["ollama/llama3"]),
        ({"connection_id": "ollama-prod"}, ["ollama/llama3"]),
        ({"query": "LLAMA"}, ["ollama/llama3"]),
        ({"model_id": "helper"}, ["custom-helper"]),
        ({"display_name": "custom"}, ["custom-helper"]),
        ({"status": "inactive"}, ["custom-helper"]),
    ],
)
async def test_list_models_supports_all_filters(kwargs: dict, expected: list[str]) -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(
        side_effect=[
            {
                "items": [
                    {
                        "id": "custom-helper",
                        "name": "Custom Helper",
                        "provider": "openai",
                        "is_active": False,
                    },
                    {
                        "id": "ollama/llama3",
                        "name": "Llama 3",
                        "provider": "ollama",
                        "connection_id": "ollama-prod",
                    },
                ]
            },
            {"items": [{"id": "custom-helper"}], "total": 1},
        ]
    )

    result = await client.list_models(api_key="token", **kwargs)

    assert [item["id"] for item in result["data"]] == expected


@pytest.mark.asyncio
async def test_update_model_access_uses_access_endpoint_for_provider_base_and_custom_ids() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"ok": True})

    for model_id in ("ollama/llama3", "gpt-4", "custom-helper"):
        await client.update_model_access(
            model_id,
            [{"type": "group", "id": "research"}],
            name="Model",
            api_key="token",
        )

    assert client.post.await_count == 3
    for call, model_id in zip(
        client.post.await_args_list, ("ollama/llama3", "gpt-4", "custom-helper")
    ):
        assert call.args == ("/api/v1/models/model/access/update", "token")
        assert call.kwargs["json"] == {
            "id": model_id,
            "name": "Model",
            "access_grants": [{"type": "group", "id": "research"}],
        }


@pytest.mark.asyncio
async def test_update_model_preserves_full_form_and_changes_base_model() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(
        return_value={
            "id": "research-assistant",
            "name": "Research Assistant",
            "base_model_id": "gpt-5.6-luna",
            "meta": {"description": "Existing description"},
            "params": {"temperature": 0.4, "system": "Existing system"},
            "access_grants": [{"type": "group", "id": "research"}],
            "is_active": True,
        }
    )
    client.post = AsyncMock(return_value={"id": "research-assistant"})

    await client.update_model(
        "research-assistant",
        base_model_id="gpt-5.6-terra",
        params={"temperature": 0.7},
        api_key="token",
    )

    client.post.assert_awaited_once_with(
        "/api/v1/models/model/update",
        "token",
        json={
            "id": "research-assistant",
            "name": "Research Assistant",
            "base_model_id": "gpt-5.6-terra",
            "meta": {"description": "Existing description"},
            "params": {"temperature": 0.7, "system": "Existing system"},
            "access_grants": [{"type": "group", "id": "research"}],
            "is_active": True,
        },
    )


@pytest.mark.asyncio
async def test_update_model_can_clear_named_params_while_preserving_the_full_form() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(
        return_value={
            "id": "the-steadfast-preacher",
            "name": "The Steadfast Preacher",
            "base_model_id": "gpt-5.6-terra",
            "meta": {"toolIds": ["progress_ledger"]},
            "params": {"temperature": 0.7, "max_tokens": 1800, "system": "Keep this"},
            "access_grants": [],
            "is_active": True,
        }
    )
    client.post = AsyncMock(return_value={"id": "the-steadfast-preacher"})

    await client.update_model(
        "the-steadfast-preacher",
        clear_params=["temperature"],
        commit_message="Remove unused temperature override",
        api_key="token",
    )

    client.post.assert_awaited_once_with(
        "/api/v1/models/model/update",
        "token",
        json={
            "id": "the-steadfast-preacher",
            "name": "The Steadfast Preacher",
            "base_model_id": "gpt-5.6-terra",
            "meta": {"toolIds": ["progress_ledger"]},
            "params": {"max_tokens": 1800, "system": "Keep this"},
            "commit_message": "Remove unused temperature override",
            "access_grants": [],
            "is_active": True,
        },
    )


@pytest.mark.asyncio
async def test_update_model_replaces_collection_knowledge_and_preserves_direct_files() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(return_value={"id": "new-kb"})
    client.get_model = AsyncMock(
        return_value={
            "id": "project-assistant",
            "name": "Project Assistant",
            "base_model_id": "gpt-5",
            "meta": {
                "knowledge": [
                    {"id": "old-kb", "type": "collection"},
                    {"id": "direct-file", "type": "file", "url": "direct-file"},
                ]
            },
            "params": {},
            "access_grants": [],
            "is_active": True,
        }
    )
    client.post = AsyncMock(return_value={"id": "project-assistant"})

    await client.update_model("project-assistant", knowledge_ids=["new-kb"], api_key="token")

    payload = client.post.await_args.kwargs["json"]
    assert payload["meta"]["knowledge"] == [
        {"id": "direct-file", "type": "file", "url": "direct-file"},
        {"id": "new-kb", "type": "collection"},
    ]


@pytest.mark.asyncio
async def test_create_model_accepts_positional_api_key() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "m1"})

    await client.create_model("m1", "Model", "gpt-5", None, None, None, None, "token")

    client.post.assert_awaited_once_with(
        "/api/v1/models/create",
        "token",
        json={
            "id": "m1",
            "name": "Model",
            "base_model_id": "gpt-5",
            "meta": {},
            "params": {},
            "access_grants": None,
        },
    )


@pytest.mark.asyncio
async def test_update_model_accepts_positional_api_key() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(
        return_value={
            "id": "m1",
            "name": "Model",
            "base_model_id": "gpt-5",
            "meta": {},
            "params": {},
            "access_grants": [],
            "is_active": True,
        }
    )
    client.post = AsyncMock(return_value={"id": "m1"})

    await client.update_model("m1", None, None, None, None, None, None, None, "token")

    client.get_model.assert_awaited_once_with("m1", "token")
    client.post.assert_awaited_once_with(
        "/api/v1/models/model/update",
        "token",
        json={
            "id": "m1",
            "name": "Model",
            "base_model_id": "gpt-5",
            "meta": {},
            "params": {},
            "access_grants": [],
            "is_active": True,
        },
    )


@pytest.mark.asyncio
async def test_create_model_validates_readable_skill_ids_before_create() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(return_value={"id": "skill-1", "write_access": True})
    client.post = AsyncMock(return_value={"id": "project-assistant"})

    await client.create_model(
        id="project-assistant",
        name="Project Assistant",
        base_model_id="gpt-5",
        skill_ids=["skill-1"],
        api_key="token",
    )

    client.get.assert_awaited_once_with("/api/v1/skills/id/skill-1", "token")
    client.post.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_model_rejects_unknown_skill_ids() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    request = httpx.Request("GET", "https://webui.example/api/v1/skills/id/missing")
    response = httpx.Response(404, request=request, text="{}")
    client.get = AsyncMock(
        side_effect=httpx.HTTPStatusError("404", request=request, response=response)
    )
    client.post = AsyncMock()

    with pytest.raises(ValueError, match="Unknown Open WebUI skill ID: missing"):
        await client.create_model(
            id="m",
            name="M",
            base_model_id="gpt-5",
            skill_ids=["missing"],
            api_key="token",
        )

    client.post.assert_not_called()


@pytest.mark.asyncio
async def test_create_model_rejects_inaccessible_skill_ids() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    request = httpx.Request("GET", "https://webui.example/api/v1/skills/id/private-skill")
    response = httpx.Response(401, request=request, text="{}")
    client.get = AsyncMock(
        side_effect=httpx.HTTPStatusError("401", request=request, response=response)
    )
    client.post = AsyncMock()

    with pytest.raises(ValueError, match="Inaccessible Open WebUI skill ID: private-skill"):
        await client.create_model(
            id="m",
            name="M",
            base_model_id="gpt-5",
            skill_ids=["private-skill"],
            api_key="token",
        )

    client.post.assert_not_called()


@pytest.mark.asyncio
async def test_update_model_persists_empty_default_feature_ids() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(
        return_value={
            "id": "custom",
            "name": "Custom",
            "base_model_id": "gpt-5",
            "meta": {"defaultFeatureIds": ["web_search", "memory"]},
            "params": {},
            "access_grants": [],
            "is_active": True,
        }
    )
    client.post = AsyncMock(return_value={"id": "custom"})

    await client.update_model("custom", default_feature_ids=[], api_key="token")

    payload = client.post.await_args.kwargs["json"]
    assert payload["meta"]["defaultFeatureIds"] == []


@pytest.mark.asyncio
async def test_update_model_skips_skill_lookup_when_clearing_skill_ids() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(
        return_value={
            "id": "custom",
            "name": "Custom",
            "base_model_id": "gpt-5",
            "meta": {"skillIds": ["skill-1"]},
            "params": {},
            "access_grants": [],
            "is_active": True,
        }
    )
    client.get = AsyncMock()
    client.post = AsyncMock(return_value={"id": "custom"})

    await client.update_model("custom", skill_ids=[], api_key="token")

    client.get.assert_not_called()
    payload = client.post.await_args.kwargs["json"]
    assert "skillIds" not in payload["meta"]


@pytest.mark.asyncio
async def test_create_model_maps_knowledge_ids_to_collection_references() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(return_value={"id": "kb-a"})
    client.post = AsyncMock(return_value={"id": "project-assistant"})

    await client.create_model(
        id="project-assistant",
        name="Project Assistant",
        base_model_id="gpt-5",
        knowledge_ids=["kb-a", "kb-b"],
        api_key="token",
    )

    client.post.assert_awaited_once_with(
        "/api/v1/models/create",
        "token",
        json={
            "id": "project-assistant",
            "name": "Project Assistant",
            "base_model_id": "gpt-5",
            "meta": {
                "knowledge": [
                    {"id": "kb-a", "type": "collection"},
                    {"id": "kb-b", "type": "collection"},
                ]
            },
            "params": {},
            "access_grants": None,
        },
    )
    assert client.get.await_count == 2


@pytest.mark.asyncio
async def test_create_model_rejects_unknown_knowledge_id() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "m"})
    response = httpx.Response(404, request=httpx.Request("GET", "http://example/kb"))
    kb_error = httpx.HTTPStatusError("404", request=response.request, response=response)
    client.get = AsyncMock(side_effect=kb_error)

    with pytest.raises(ValueError, match="Unknown Open WebUI knowledge base ID: missing-kb"):
        await client.create_model(
            id="m",
            name="M",
            base_model_id="gpt-5",
            knowledge_ids=["missing-kb"],
            api_key="token",
        )

    client.post.assert_not_called()


@pytest.mark.asyncio
async def test_request_wraps_json_lists_for_mcp_structured_content() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")

    class Response:
        headers = {"content-type": "application/json"}

        def raise_for_status(self) -> None:
            pass

        def json(self) -> list[dict[str, str]]:
            return [{"id": "model-a"}]

    class AsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, *args, **kwargs):
            return Response()

    with patch("openwebui_mcp.client.httpx.AsyncClient", return_value=AsyncClient()):
        result = await client.get("/api/v1/models/export")

    assert result == {"data": [{"id": "model-a"}]}


@pytest.mark.asyncio
async def test_upload_text_file_forwards_session_token_and_multipart_payload() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")

    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, str]:
            return {"id": "file-1"}

    class AsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            return Response()

    fake = AsyncClient()
    with patch("openwebui_mcp.client.httpx.AsyncClient", return_value=fake):
        result = await client.upload_text_file("update.md", "# Update", "session-token")

    assert result == {"id": "file-1"}
    assert fake.args == ("https://webui.example/api/v1/files/",)
    assert fake.kwargs["headers"] == {
        "Accept": "application/json",
        "Authorization": "Bearer session-token",
    }
    assert fake.kwargs["params"] == {
        "process": "true",
        "process_in_background": "true",
    }
    assert fake.kwargs["data"] == {"metadata": "{}"}
    assert fake.kwargs["files"]["file"][0] == "update.md"
    assert fake.kwargs["files"]["file"][1] == b"# Update"


@pytest.mark.asyncio
async def test_upload_file_bytes_puts_processing_flags_in_query_params() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")

    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, str]:
            return {"id": "file-9"}

    class AsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            self.kwargs = kwargs
            return Response()

    fake = AsyncClient()
    with patch("openwebui_mcp.client.httpx.AsyncClient", return_value=fake):
        await client._upload_file_bytes(
            "doc.md",
            b"# Doc",
            "text/markdown",
            "session-token",
            knowledge_id="kb-9",
            process_in_background=True,
        )

    assert fake.kwargs["params"] == {
        "process": "true",
        "process_in_background": "true",
    }
    assert fake.kwargs["data"] == {"metadata": json.dumps({"knowledge_id": "kb-9"})}
    assert "process" not in fake.kwargs["data"]


@pytest.mark.asyncio
async def test_add_knowledge_file_uploads_text_and_links_via_metadata() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client._upload_file_bytes = AsyncMock(return_value={"id": "file-1"})
    client.add_file_to_knowledge = AsyncMock()

    result = await client.add_knowledge_file(
        filename="notes.md",
        content="# Notes",
        knowledge_id="kb-1",
        api_key="session-token",
    )

    client._upload_file_bytes.assert_awaited_once_with(
        "notes.md",
        b"# Notes",
        "text/markdown",
        "session-token",
        knowledge_id="kb-1",
    )
    client.add_file_to_knowledge.assert_not_called()
    assert result["mode"] == "upload"
    assert result["file_id"] == "file-1"
    assert result["knowledge_id"] == "kb-1"


@pytest.mark.asyncio
async def test_add_knowledge_file_uploads_base64_without_knowledge_link() -> None:
    import base64

    client = OpenWebUIClient(base_url="https://webui.example")
    client._upload_file_bytes = AsyncMock(return_value={"id": "file-2"})
    client.add_file_to_knowledge = AsyncMock()

    payload = base64.b64encode(b"%PDF-1.4").decode()
    result = await client.add_knowledge_file(
        filename="packet.pdf",
        content_base64=payload,
        api_key="session-token",
    )

    client._upload_file_bytes.assert_awaited_once_with(
        "packet.pdf",
        b"%PDF-1.4",
        "application/pdf",
        "session-token",
        knowledge_id=None,
    )
    client.add_file_to_knowledge.assert_not_called()
    assert result["mode"] == "upload"
    assert result["file_id"] == "file-2"


@pytest.mark.asyncio
async def test_add_knowledge_file_attaches_existing_file_id() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.add_file_to_knowledge = AsyncMock(return_value={"id": "kb-1"})

    result = await client.add_knowledge_file(
        file_id="file-9",
        knowledge_id="kb-1",
        api_key="session-token",
    )

    client.add_file_to_knowledge.assert_awaited_once_with("kb-1", "file-9", "session-token")
    assert result == {"mode": "attach", "file_id": "file-9", "knowledge": {"id": "kb-1"}}


@pytest.mark.asyncio
async def test_add_knowledge_file_requires_single_source() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")

    with pytest.raises(ValueError, match="exactly one"):
        await client.add_knowledge_file(
            filename="notes.md",
            content="# Notes",
            content_base64="bm90ZXM=",
        )


@pytest.mark.asyncio
async def test_add_knowledge_file_requires_knowledge_id_for_attach() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")

    with pytest.raises(ValueError, match="knowledge_id is required"):
        await client.add_knowledge_file(file_id="file-9")


@pytest.mark.asyncio
async def test_add_user_to_group_uses_user_ids_payload() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "group-1"})

    await client.add_user_to_group("group-1", "user-1", "token")

    client.post.assert_awaited_once_with(
        "/api/v1/groups/id/group-1/users/add",
        "token",
        json={"user_ids": ["user-1"]},
    )


@pytest.mark.asyncio
async def test_update_model_rejects_stale_version_before_write() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(return_value={"id": "agent", "version_id": "new"})
    client.post = AsyncMock()
    with pytest.raises(ValueError, match="Model version changed"):
        await client.update_model("agent", params={"system": "revised"}, expected_version_id="old")
    client.post.assert_not_called()
