import asyncio
import json
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]

def test_mcp_synthetic(tmp_path):
    pytest.importorskip('mcp')
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    import shutil
    server = tmp_path / 'src/mcp_server/server.py'
    server.parent.mkdir(parents=True)
    shutil.copy2(ROOT/'src/mcp_server/server.py', server)
    shutil.copy2(ROOT/'src/mcp_server/path_policy.py', server.parent)
    shutil.copy2(ROOT/'knowledge_vi.py', tmp_path)
    shutil.copy2(ROOT/'sandbox_vi.py', tmp_path)
    project = tmp_path/'projects/synthetic'
    project.mkdir(parents=True)
    (project/'fused_evidence.json').write_text(json.dumps(dict(project_id='synthetic',source='synthetic.avi',duration_seconds=6,coverage={},recurring_text_candidates=[],recurring_objects=[],workflow_candidates=[],limitations=[],timeline=[])))
    def is_error(result):
        fields = result.model_dump(by_alias=True)
        if 'isError' in fields:
            return fields['isError']
        if 'is_error' in fields:
            return fields['is_error']
        raise AssertionError('Unexpected MCP result schema')
    async def run():
        async with stdio_client(StdioServerParameters(command=sys.executable,args=[str(server)])) as (read,write):
            async with ClientSession(read,write) as session:
                await session.initialize()
                names={t.name for t in (await session.list_tools()).tools}
                assert {'list_videos','get_video_summary','get_native_frame','search_ocr'} <= names
                result=await session.call_tool('get_video_summary',{'project_id':'synthetic'})
                assert not is_error(result)
                assert 'synthetic' in str(result)
                result=await session.call_tool('get_video_summary',{'project_id':'../outside'})
                assert is_error(result)
    asyncio.run(run())
