from unittest.mock import AsyncMock, patch

import httpx
import pytest

from openwebui_mcp.client import OpenWebUIClient


@pytest.mark.asyncio
async def test_list_users_fetches_all_admin_pages() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(
        side_effect=[
            {"users": [{"id": f"user-{index}"} for index in range(30)], "total": 45},
            {"users": [{"id": f"user-{index}"} for index in range(30, 45)], "total": 45},
        ]
    )

    result = await client.list_users(api_key="token")

    assert [user["id"] for user in result["users"]] == [f"user-{index}" for index in range(45)]
    assert result["total"] == 45
    assert client.get.await_args_list[0].args == ("/api/v1/users/?page=1", "token")
    assert client.get.await_args_list[1].args == ("/api/v1/users/?page=2", "token")


@pytest.mark.asyncio
async def test_list_files_returns_one_page_without_content() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(
        return_value={
            "items": [
                {
                    "id": f"file-{index}",
                    "meta": {"data": {"knowledge_id": "kb-1"}},
                    "data": {"content": "extracted text"},
                }
                for index in range(50)
            ],
            "total": 55,
        }
    )
    result = await client.list_files(api_key="token")
    assert len(result["items"]) == 50
    assert all("data" not in file for file in result["items"])
    assert result["items"][0]["knowledge_ids"] == ["kb-1"]
    assert result["total"] == 55
    assert result["next_page"] == 2
    client.get.assert_awaited_once_with(
        "/api/v1/files/", "token", params={"page": 1, "content": False}
    )
    client.get = AsyncMock(
        return_value={"items": [{"id": f"file-{index}"} for index in range(50, 55)], "total": 55}
    )
    result = await client.list_files(api_key="token", page=2)
    assert len(result["items"]) == 5
    assert result["next_page"] is None


@pytest.mark.asyncio
async def test_list_knowledge_fetches_all_30_item_pages_and_compacts_records() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(
        side_effect=[
            {
                "items": [
                    {
                        "id": f"knowledge-{index}",
                        "name": f"Knowledge {index}",
                        "description": "description",
                        "access_grants": [{"id": "group-1"}],
                        "internal": "omitted",
                    }
                    for index in range(30)
                ],
                "total": 45,
            },
            {
                "items": [
                    {
                        "id": f"knowledge-{index}",
                        "name": f"Knowledge {index}",
                        "description": "description",
                        "access_grants": [],
                        "internal": "omitted",
                    }
                    for index in range(30, 45)
                ],
                "total": 45,
            },
        ]
    )

    result = await client.list_knowledge(api_key="token")

    assert [item["id"] for item in result["items"]] == [f"knowledge-{index}" for index in range(45)]
    assert result["total"] == 45
    assert result["items"][0] == {
        "id": "knowledge-0",
        "name": "Knowledge 0",
        "description": "description",
        "access_grant_count": 1,
    }
    assert "internal" not in result["items"][0]
    assert [call.args for call in client.get.await_args_list] == [
        ("/api/v1/knowledge/?page=1", "token"),
        ("/api/v1/knowledge/?page=2", "token"),
    ]


@pytest.mark.asyncio
async def test_list_knowledge_stops_on_empty_page_and_handles_invalid_total() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(
        side_effect=[
            {"items": [{"id": "knowledge-1", "access_grants": None}], "total": 60},
            {"items": []},
        ]
    )

    result = await client.list_knowledge(api_key="token")

    assert result["items"] == [{"id": "knowledge-1"}]
    assert [call.args for call in client.get.await_args_list] == [
        ("/api/v1/knowledge/?page=1", "token"),
        ("/api/v1/knowledge/?page=2", "token"),
    ]

    client.get = AsyncMock(return_value={"items": [{"id": "knowledge-1"}], "total": "60"})
    result = await client.list_knowledge(api_key="token")

    assert result["items"] == [{"id": "knowledge-1", "access_grant_count": 0}]
    client.get.assert_awaited_once_with("/api/v1/knowledge/?page=1", "token")


@pytest.mark.asyncio
async def test_get_model_uses_query_parameter_for_slash_safe_id() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(return_value={"id": "provider/model"})

    await client.get_model("provider/model", "token")

    client.get.assert_awaited_once_with("/api/v1/models/model?id=provider%2Fmodel", "token")


@pytest.mark.asyncio
async def test_get_config_uses_current_open_webui_export_endpoint() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(return_value={"ui.banners": []})

    result = await client.get_config(api_key="token")

    assert result == {"ui.banners": []}
    client.get.assert_awaited_once_with("/api/v1/configs/export", "token")


@pytest.mark.asyncio
async def test_search_files_passes_filename_as_encoded_query_parameter() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(return_value={"data": []})

    await client.search_files("quarterly report & notes/*.pdf", "token")

    client.get.assert_awaited_once_with(
        "/api/v1/files/search",
        "token",
        params={
            "filename": "quarterly report & notes/*.pdf",
            "content": False,
            "skip": 0,
            "limit": 100,
        },
    )


@pytest.mark.asyncio
async def test_file_and_knowledge_ids_are_encoded_as_path_segments() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(return_value={})
    client.delete = AsyncMock(return_value={})

    await client.get_file("folder/file id")
    await client.delete_knowledge("tenant/knowledge id")

    assert client.get.await_args.args == ("/api/v1/files/folder%2Ffile%20id", None)
    client.delete.assert_awaited_once_with("/api/v1/knowledge/tenant%2Fknowledge%20id/delete", None)


@pytest.mark.asyncio
async def test_skill_mutations_use_open_webui_routes_and_encoded_ids() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.delete = AsyncMock(return_value=True)
    client.get = AsyncMock(return_value={"id": "skill-1", "is_active": True})
    client.post = AsyncMock(return_value={"id": "skill-1", "is_active": False})

    await client.delete_skill("skill-1", "token")
    await client.set_skill_active("skill-1", False, "token")

    client.delete.assert_awaited_once_with("/api/v1/skills/id/skill-1/delete", "token")
    client.get.assert_awaited_once_with("/api/v1/skills/id/skill-1", "token")
    client.post.assert_awaited_once_with("/api/v1/skills/id/skill-1/toggle", "token")


@pytest.mark.asyncio
async def test_set_skill_active_skips_toggle_when_already_in_requested_state() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(return_value={"id": "skill-1", "is_active": True})
    client.post = AsyncMock()

    result = await client.set_skill_active("skill-1", True, "token")

    assert result["is_active"] is True
    client.post.assert_not_awaited()


@pytest.mark.asyncio
async def test_mutation_routes_match_current_open_webui_source() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.delete = AsyncMock(return_value={})
    client.post = AsyncMock(return_value={})

    await client.delete_group("group-1", "token")
    await client.delete_tool("tool-1", "token")
    await client.delete_function("function-1", "token")
    await client.create_folder("Research", api_key="token")
    await client.archive_chat("chat-1", "token")
    await client.clone_chat("chat-1", "token")

    assert [call.args for call in client.delete.await_args_list] == [
        ("/api/v1/groups/id/group-1/delete", "token"),
        ("/api/v1/tools/id/tool-1/delete", "token"),
        ("/api/v1/functions/id/function-1/delete", "token"),
    ]
    assert [call.args for call in client.post.await_args_list] == [
        ("/api/v1/folders/", "token"),
        ("/api/v1/chats/chat-1/archive", "token"),
        ("/api/v1/chats/chat-1/clone", "token"),
    ]


@pytest.mark.asyncio
async def test_note_create_and_update_use_open_webui_data_shape() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "note-1"})

    await client.create_note("Audit", "# Change recorded", "token")
    await client.update_note("note-1", content="# Updated", api_key="token")

    assert [call.args for call in client.post.await_args_list] == [
        (
            "/api/v1/notes/create",
            "token",
        ),
        (
            "/api/v1/notes/note-1/update",
            "token",
        ),
    ]
    assert [call.kwargs["json"] for call in client.post.await_args_list] == [
        {"title": "Audit", "data": {"content": {"md": "# Change recorded"}}},
        {"data": {"content": {"md": "# Updated"}}},
    ]


@pytest.mark.asyncio
async def test_create_folder_maps_project_configuration() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "folder-1"})

    await client.create_folder(
        "Research",
        system_prompt="Use primary sources.",
        knowledge_ids=["kb-1"],
        api_key="token",
    )

    client.post.assert_awaited_once_with(
        "/api/v1/folders/",
        "token",
        json={
            "name": "Research",
            "data": {
                "system_prompt": "Use primary sources.",
                "files": [{"id": "kb-1", "type": "collection"}],
            },
        },
    )


@pytest.mark.asyncio
async def test_update_folder_preserves_non_collection_attachments() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_folder = AsyncMock(
        return_value={
            "data": {
                "system_prompt": "Old prompt",
                "files": [
                    {"id": "old-kb", "type": "collection"},
                    {"id": "file-1", "type": "file"},
                    {"id": "note-1", "type": "note"},
                ],
                "other": "preserved",
            }
        }
    )
    client.post = AsyncMock(return_value={"id": "folder-1"})

    await client.update_folder(
        "folder-1",
        system_prompt="New prompt",
        knowledge_ids=["new-kb"],
        api_key="token",
    )

    client.post.assert_awaited_once_with(
        "/api/v1/folders/folder-1/update",
        "token",
        json={
            "data": {
                "system_prompt": "New prompt",
                "files": [
                    {"id": "file-1", "type": "file"},
                    {"id": "note-1", "type": "note"},
                    {"id": "new-kb", "type": "collection"},
                ],
                "other": "preserved",
            }
        },
    )


@pytest.mark.asyncio
async def test_create_tool_always_sends_metadata_object() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "weather_tool"})

    await client.create_tool("weather_tool", "Weather", "class Tools: pass", api_key="token")

    client.post.assert_awaited_once_with(
        "/api/v1/tools/create",
        "token",
        json={"id": "weather_tool", "name": "Weather", "content": "class Tools: pass", "meta": {}},
    )


@pytest.mark.asyncio
async def test_create_function_always_sends_metadata_object() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "my_filter"})

    await client.create_function(
        "my_filter",
        "My Filter",
        "filter",
        '"""title: Example"""\nclass Filter: pass',
        api_key="token",
    )

    client.post.assert_awaited_once_with(
        "/api/v1/functions/create",
        "token",
        json={
            "id": "my_filter",
            "name": "My Filter",
            "type": "filter",
            "content": '"""title: Example"""\nclass Filter: pass',
            "meta": {},
        },
    )


@pytest.mark.asyncio
async def test_update_tool_sends_complete_form_and_preserves_metadata() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_tool = AsyncMock(
        return_value={
            "id": "weather_tool",
            "name": "Existing Weather",
            "content": "class Tools: pass",
            "meta": {"description": "Existing description", "manifest": {}},
        }
    )
    client.post = AsyncMock(return_value={"id": "weather_tool"})

    await client.update_tool("weather_tool", name="Updated Weather", api_key="token")

    client.get_tool.assert_awaited_once_with("weather_tool", "token")
    client.post.assert_awaited_once_with(
        "/api/v1/tools/id/weather_tool/update",
        "token",
        json={
            "id": "weather_tool",
            "name": "Updated Weather",
            "content": "class Tools: pass",
            "meta": {"description": "Existing description", "manifest": {}},
        },
    )


@pytest.mark.asyncio
async def test_update_function_sends_complete_form_and_preserves_metadata() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_function = AsyncMock(
        return_value={
            "id": "my_filter",
            "name": "Existing Filter",
            "type": "filter",
            "content": '"""title: Old"""\nclass Filter: pass',
            "meta": {"description": "Keep me", "manifest": {"title": "Old"}},
        }
    )
    client.post = AsyncMock(return_value={"id": "my_filter"})

    await client.update_function(
        "my_filter",
        content='"""title: New"""\nclass Filter: pass',
        api_key="token",
    )

    client.get_function.assert_awaited_once_with("my_filter", "token")
    client.post.assert_awaited_once_with(
        "/api/v1/functions/id/my_filter/update",
        "token",
        json={
            "id": "my_filter",
            "name": "Existing Filter",
            "content": '"""title: New"""\nclass Filter: pass',
            "meta": {"description": "Keep me", "manifest": {"title": "Old"}},
        },
    )


@pytest.mark.asyncio
async def test_request_error_preserves_body_without_credentials() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    token = "super-secret-token"
    request = httpx.Request("POST", "https://webui.example/api/v1/tools/create")
    response = httpx.Response(
        422,
        request=request,
        headers={"content-type": "application/json"},
        content=b'{"detail":"meta is required"}',
    )

    class AsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def request(self, *args, **kwargs):
            return response

    with patch("openwebui_mcp.client.httpx.AsyncClient", return_value=AsyncClient()):
        with pytest.raises(httpx.HTTPStatusError) as error:
            await client.post("/api/v1/tools/create", token, json={})

    assert "Request failed." in str(error.value)
    assert "meta is required" not in str(error.value)
    assert token not in str(error.value)


@pytest.mark.asyncio
async def test_update_folder_access_uses_open_webui_access_form() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "folder-1", "name": "Research"})
    grants = [{"principal_type": "group", "principal_id": "research", "permission": "write"}]

    result = await client.update_folder_access("folder-1", grants, "token")

    assert result == {"id": "folder-1", "name": "Research"}
    client.post.assert_awaited_once_with(
        "/api/v1/folders/folder-1/access/update",
        "token",
        json={"access_grants": grants},
    )


@pytest.mark.asyncio
async def test_update_note_access_uses_open_webui_access_form_including_empty_grants() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "note-1", "access_grants": []})

    result = await client.update_note_access("note-1", [], "token")

    assert result["access_grants"] == []
    client.post.assert_awaited_once_with(
        "/api/v1/notes/note-1/access/update",
        "token",
        json={"access_grants": []},
    )


@pytest.mark.asyncio
async def test_update_tool_access_uses_open_webui_access_form() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "tool-1"})
    grants = [{"principal_type": "group", "principal_id": "editors", "permission": "read"}]

    await client.update_tool_access("tool-1", grants, "token")

    client.post.assert_awaited_once_with(
        "/api/v1/tools/id/tool-1/access/update",
        "token",
        json={"access_grants": grants},
    )


@pytest.mark.asyncio
async def test_create_note_omits_access_grants_when_not_supplied() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "note-1"})

    await client.create_note("Audit", "# Body", "token")

    client.post.assert_awaited_once_with(
        "/api/v1/notes/create",
        "token",
        json={"title": "Audit", "data": {"content": {"md": "# Body"}}},
    )


@pytest.mark.asyncio
async def test_create_note_includes_access_grants_when_supplied() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "note-1"})
    grants = [{"principal_type": "group", "principal_id": "team", "permission": "read"}]

    await client.create_note("Shared", "# Body", "token", access_grants=grants)

    client.post.assert_awaited_once_with(
        "/api/v1/notes/create",
        "token",
        json={
            "title": "Shared",
            "data": {"content": {"md": "# Body"}},
            "access_grants": grants,
        },
    )


@pytest.mark.asyncio
async def test_create_tool_omits_access_grants_when_not_supplied() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "weather_tool"})

    await client.create_tool("weather_tool", "Weather", "class Tools: pass", api_key="token")

    assert client.post.await_args.kwargs["json"] == {
        "id": "weather_tool",
        "name": "Weather",
        "content": "class Tools: pass",
        "meta": {},
    }


@pytest.mark.asyncio
async def test_create_tool_includes_access_grants_when_supplied() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "weather_tool"})
    grants = [{"principal_type": "group", "principal_id": "team", "permission": "write"}]

    await client.create_tool(
        "weather_tool",
        "Weather",
        "class Tools: pass",
        access_grants=grants,
        api_key="token",
    )

    client.post.assert_awaited_once_with(
        "/api/v1/tools/create",
        "token",
        json={
            "id": "weather_tool",
            "name": "Weather",
            "content": "class Tools: pass",
            "meta": {},
            "access_grants": grants,
        },
    )


@pytest.mark.asyncio
async def test_create_tool_positional_api_key_with_keyword_access_grants() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "weather_tool"})
    grants = [{"principal_type": "group", "principal_id": "team", "permission": "read"}]

    await client.create_tool(
        "weather_tool",
        "Weather",
        "class Tools: pass",
        None,
        "legacy-session-token",
        access_grants=grants,
    )

    client.post.assert_awaited_once_with(
        "/api/v1/tools/create",
        "legacy-session-token",
        json={
            "id": "weather_tool",
            "name": "Weather",
            "content": "class Tools: pass",
            "meta": {},
            "access_grants": grants,
        },
    )


@pytest.mark.asyncio
async def test_update_knowledge_access_uses_open_webui_access_form() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.post = AsyncMock(return_value={"id": "knowledge-1", "name": "Research"})
    grants = [{"principal_type": "group", "principal_id": "research", "permission": "write"}]

    result = await client.update_knowledge_access("knowledge-1", grants, "token")

    assert result == {"id": "knowledge-1", "name": "Research"}
    client.post.assert_awaited_once_with(
        "/api/v1/knowledge/knowledge-1/access/update",
        "token",
        json={"access_grants": grants},
    )


@pytest.mark.asyncio
async def test_update_tool_server_config_preserves_other_connections_and_fields() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get = AsyncMock(
        return_value={
            "TOOL_SERVER_CONNECTIONS": [
                {
                    "url": "http://member:8000/mcp",
                    "type": "mcp",
                    "info": {"id": "member", "description": "Old"},
                    "config": {"enable": True, "function_name_filter_list": ["old"]},
                },
                {"url": "http://other:8000/mcp", "info": {"id": "other"}},
            ]
        }
    )
    client.post = AsyncMock(return_value={"ok": True})

    await client.update_tool_server_config(
        "member",
        ["list_folders", "update_folder"],
        description="Permission-scoped model, knowledge, and project management",
        name="WebUI Management",
        api_key="token",
    )

    client.post.assert_awaited_once_with(
        "/api/v1/configs/tool_servers",
        "token",
        json={
            "TOOL_SERVER_CONNECTIONS": [
                {
                    "url": "http://member:8000/mcp",
                    "type": "mcp",
                    "info": {
                        "id": "member",
                        "description": "Permission-scoped model, knowledge, and project management",
                        "name": "WebUI Management",
                    },
                    "config": {
                        "enable": True,
                        "function_name_filter_list": ["list_folders", "update_folder"],
                    },
                },
                {"url": "http://other:8000/mcp", "info": {"id": "other"}},
            ]
        },
    )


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

    from unittest.mock import patch

    with patch("openwebui_mcp.client.httpx.AsyncClient", return_value=AsyncClient()):
        result = await client.get("/api/v1/models/export")

    assert result == {"data": [{"id": "model-a"}]}


@pytest.mark.asyncio
async def test_default_prompt_suggestions_use_export_and_current_update_route() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_config = AsyncMock(return_value={"ui.prompt_suggestions": [{"content": "Hi"}]})
    client.post = AsyncMock(return_value={"data": [{"content": "Updated"}]})

    assert await client.get_default_prompt_suggestions("token") == {
        "suggestions": [{"content": "Hi"}]
    }
    await client.set_default_prompt_suggestions([{"content": "Updated"}], "token")

    client.post.assert_awaited_once_with(
        "/api/v1/configs/suggestions",
        "token",
        json={"suggestions": [{"content": "Updated"}]},
    )


@pytest.mark.asyncio
async def test_update_model_preserves_required_fields_and_merges_parameters() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_model = AsyncMock(
        return_value={
            "id": "writing-coach",
            "name": "Writing Coach",
            "base_model_id": "gpt-5",
            "meta": {"description": "Existing description"},
            "params": {"temperature": 0.4},
            "access_grants": [{"type": "group", "id": "editors"}],
            "is_active": True,
        }
    )
    client.post = AsyncMock(return_value={"id": "writing-coach"})

    await client.update_model(
        "writing-coach",
        params={"system": "Help with writing", "temperature": 0.7},
        api_key="token",
    )

    client.post.assert_awaited_once_with(
        "/api/v1/models/model/update",
        "token",
        json={
            "id": "writing-coach",
            "name": "Writing Coach",
            "base_model_id": "gpt-5",
            "meta": {"description": "Existing description"},
            "params": {"temperature": 0.7, "system": "Help with writing"},
            "access_grants": [{"type": "group", "id": "editors"}],
            "is_active": True,
        },
    )


@pytest.mark.asyncio
async def test_update_prompt_uses_id_and_preserves_required_fields() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    client.get_prompt = AsyncMock(
        return_value={
            "id": "prompt-123",
            "command": "/coach",
            "name": "Writing coach",
            "content": "Existing content",
            "data": {"audience": "internal"},
            "meta": {"description": "Existing prompt"},
            "tags": ["writing"],
            "access_grants": [],
        }
    )
    client.post = AsyncMock(return_value={"id": "prompt-123"})

    await client.update_prompt("prompt-123", content="Updated content", api_key="token")

    client.post.assert_awaited_once_with(
        "/api/v1/prompts/id/prompt-123/update",
        "token",
        json={
            "command": "/coach",
            "name": "Writing coach",
            "content": "Updated content",
            "data": {"audience": "internal"},
            "meta": {"description": "Existing prompt"},
            "tags": ["writing"],
            "access_grants": [],
        },
    )


@pytest.mark.asyncio
async def test_rename_tool_server_preserves_filter_and_access_grants() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    config = {
        "enable": True,
        "function_name_filter_list": ["get_model"],
        "access_grants": [{"principal_id": "group-1"}],
    }
    client.get = AsyncMock(
        return_value={
            "TOOL_SERVER_CONNECTIONS": [{"info": {"id": "member", "name": "Old"}, "config": config}]
        }
    )
    client.post = AsyncMock(return_value={})
    await client.update_tool_server_config("member", name="WebUI Management", api_key="token")
    client.post.assert_awaited_once_with(
        "/api/v1/configs/tool_servers",
        "token",
        json={
            "TOOL_SERVER_CONNECTIONS": [
                {"info": {"id": "member", "name": "WebUI Management"}, "config": config}
            ]
        },
    )


@pytest.mark.asyncio
async def test_search_files_returns_empty_results_on_upstream_no_match() -> None:
    client = OpenWebUIClient(base_url="https://webui.example")
    request = httpx.Request("GET", "https://webui.example/api/v1/files/search")
    response = httpx.Response(404, request=request)
    client.get = AsyncMock(
        side_effect=httpx.HTTPStatusError("No files", request=request, response=response)
    )
    assert await client.search_files("missing.md", "token") == {"data": []}
