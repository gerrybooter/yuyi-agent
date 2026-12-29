import json
import httpx
import pytest
from fastapi.testclient import TestClient
from yuyi.app import create_app
from yuyi.persona import build_v2_messages
from yuyi.provider import Provider
from yuyi.store import uid


@pytest.mark.parametrize('status,expected',[(401,'密钥鉴权失败'),(402,'余额不足'),(404,'接口路径或模型不存在'),(429,'频率或并发')])
def test_provider_errors_explain_cause_without_exposing_key(tmp_path,status,expected):
    def handler(request):
        return httpx.Response(status,json={'error':{'message':'failed placeholder-not-a-real-key'}})
    with TestClient(create_app(tmp_path,httpx.MockTransport(handler))) as client:
        setup(client)
        response=client.post('/api/settings/test')
        assert response.status_code==502
        assert expected in response.json()['detail']
        assert 'placeholder-not-a-real-key' not in response.text


def test_provider_errors_extract_top_level_message_and_redact_key(tmp_path):
    def handler(request):
        return httpx.Response(
            400,
            json={
                'code': 'InvalidParameter',
                'message': 'The product is not activated for placeholder-not-a-real-key',
                'request_id': 'req-123',
            },
        )
    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        setup(client)
        response = client.post('/api/settings/test')
        assert response.status_code == 502
        detail = response.json()['detail']
        assert '服务提示：The product is not activated' in detail
        assert 'placeholder-not-a-real-key' not in detail
        assert '[已隐藏密钥]' in detail


def test_network_permission_error_is_not_reported_as_bad_key(tmp_path):
    def handler(request):
        denied=PermissionError(13,'denied')
        denied.winerror=10013
        raise httpx.ConnectError('connection failed',request=request) from denied
    with TestClient(create_app(tmp_path,httpx.MockTransport(handler))) as client:
        setup(client)
        response=client.post('/api/settings/test')
        assert response.status_code==502
        assert '10013' in response.json()['detail']
        assert '这不是密钥鉴权失败' in response.json()['detail']


def test_read_timeout_has_specific_message(tmp_path):
    def handler(request):
        raise httpx.ReadTimeout('timeout',request=request)
    with TestClient(create_app(tmp_path,httpx.MockTransport(handler))) as client:
        setup(client)
        response=client.post('/api/settings/test')
        assert '等待模型回复超过75秒' in response.json()['detail']


def setup(client):
    wid=client.post('/api/workspaces',json={'name':'legacy-provider','strategy':'lifecycle'}).raise_for_status().json()['id']
    sid=client.get(f'/api/workspaces/{wid}/sessions').json()[0]['id']
    response=client.put('/api/settings',json={'provider':'api','base_url':'https://model.example/v1','model':'test-model','api_key':'placeholder-not-a-real-key','json_mode':True})
    assert 'api_key' not in response.json()
    return wid,sid


def test_api_pipeline_and_usage_are_real_protocol_mocked(tmp_path):
    requests=[]
    def handler(request):
        payload=json.loads(request.content);requests.append(payload)
        assert request.url.path=='/v1/chat/completions'
        if 'response_format' in payload:
            text=json.loads(payload['messages'][-1]['content'])['current_user_text']
            content=json.dumps({'memories':[{'key':'admission','content':text,'evidence_quote':text,'kind':'episode','importance':.9,'topics':['学习']}]},ensure_ascii=False)
        else:content='收到，我会按当前话题回应。'
        return httpx.Response(200,json={'choices':[{'message':{'content':content}}],'usage':{'prompt_tokens':100,'completion_tokens':25}})
    with TestClient(create_app(tmp_path,httpx.MockTransport(handler))) as client:
        wid,sid=setup(client)
        response=client.post(f'/api/workspaces/{wid}/sessions/{sid}/chat',json={'content':'我拿到了录取通知。','request_id':uid()})
        assert response.status_code==200
        assert response.json()['debug']['provider']=='api'
        assert len(response.json()['debug']['calls'])==2
        assert all(c['input_tokens']==100 for c in response.json()['debug']['calls'])
        assert len(requests)==2
        assert 'placeholder-not-a-real-key' not in json.dumps(response.json())
        assert 'placeholder-not-a-real-key' not in (tmp_path/'settings.json').read_text()


def test_failed_reply_does_not_silently_become_demo(tmp_path):
    def handler(request):
        body=json.loads(request.content)
        if 'response_format' in body:
            return httpx.Response(200,json={'choices':[{'message':{'content':'{"memories":[]}'}}]})
        return httpx.Response(503,json={'error':{'message':'unavailable'}})
    with TestClient(create_app(tmp_path,httpx.MockTransport(handler))) as client:
        wid,sid=setup(client)
        response=client.post(f'/api/workspaces/{wid}/sessions/{sid}/chat',json={'content':'今天聊聊天。','request_id':uid()})
        assert response.status_code==502
        assert not client.app.state.store.rows("SELECT id FROM messages WHERE role='assistant'")


def test_malformed_extraction_warns_without_inventing_memories(tmp_path):
    def handler(request):
        body=json.loads(request.content)
        content='not-json' if 'response_format' in body else '真实接口回复（测试替身）。'
        return httpx.Response(200,json={'choices':[{'message':{'content':content}}]})
    with TestClient(create_app(tmp_path,httpx.MockTransport(handler))) as client:
        wid,sid=setup(client)
        response=client.post(f'/api/workspaces/{wid}/sessions/{sid}/chat',json={'content':'我拿到录取通知了。','request_id':uid()})
        assert response.status_code==200
        assert response.json()['debug']['warnings']
        assert client.get(f'/api/workspaces/{wid}/memories').json()==[]


def test_optional_embedding_recalls_cross_wording_and_hides_embedding_key(tmp_path):
    def fake_vector(text):
        # 将“升学喜讯”与“去校区办手续”映射到同一语义方向（二者无字面二元重合）
        if any(w in text for w in ('升学喜讯', '校区手续')):
            return [0.95, 0.05, 0.0]
        return [0.0, 0.05, 0.95]

    def handler(request):
        body = json.loads(request.content)
        if request.url.path.endswith('/embeddings'):
            assert request.headers.get('Authorization') == 'Bearer emb-secret-token'
            inputs = body['input']
            data = [{'index': idx, 'embedding': fake_vector(item)} for idx, item in enumerate(inputs)]
            return httpx.Response(200, json={'data': data, 'usage': {'prompt_tokens': 12}})
        if 'response_format' in body:
            text = json.loads(body['messages'][-1]['content'])['current_user_text']
            if '升学喜讯' in text:
                mem = [{'key': 'grad_offer', 'content': text, 'evidence_quote': text, 'kind': 'episode', 'importance': 0.9, 'topics': []}]
            else:
                mem = []
            return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps({'memories': mem}, ensure_ascii=False)}}], 'usage': {'prompt_tokens': 40, 'completion_tokens': 15}})
        return httpx.Response(200, json={'choices': [{'message': {'content': '祝贺，手续慢慢办别着急。'}}], 'usage': {'prompt_tokens': 60, 'completion_tokens': 20}})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid = client.post('/api/workspaces', json={'name': 'legacy-embed', 'strategy': 'lifecycle'}).raise_for_status().json()['id']
        s1 = client.get(f'/api/workspaces/{wid}/sessions').json()[0]['id']
        saved = client.put('/api/settings', json={
            'provider': 'api',
            'base_url': 'https://model.example/v1',
            'model': 'test-chat',
            'api_key': 'chat-secret-token',
            'embedding_base_url': 'https://embed.example/v1',
            'embedding_model': 'bge-m3',
            'embedding_api_key': 'emb-secret-token',
            'json_mode': True,
        }).json()
        assert 'embedding_api_key' not in saved
        assert saved['has_embedding_key'] is True
        assert client.post('/api/settings/test').status_code == 200

        assert client.post(f'/api/workspaces/{wid}/sessions/{s1}/chat', json={'content': '昨天收到了升学喜讯！', 'request_id': uid()}).status_code == 200
        s2 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '新会话'}).json()['id']
        res2 = client.post(f'/api/workspaces/{wid}/sessions/{s2}/chat', json={'content': '下周要去办校区手续了。', 'request_id': uid()}).json()
        assert any('升学喜讯' in m['content'] for m in res2['debug']['selected_memories'])
        assert any(c['stage'] == 'embed' for c in res2['debug']['calls'])
        assert 'emb-secret-token' not in json.dumps(res2)


def test_v2_banter_uses_lean_prompt_without_scripts_and_rewrites_cliches(tmp_path):
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if 'response_format' in body:
            return httpx.Response(200, json={'choices': [{'message': {'content': '{"memories":[]}'}}], 'usage': {'prompt_tokens': 20, 'completion_tokens': 5}})
        sys_msg = body['messages'][0]['content']
        if '口语去 AI 腔改写器' in sys_msg:
            return httpx.Response(200, json={'choices': [{'message': {'content': '企鹅搬家去了冰箱冷冻层。'}}]})
        user_msg = body['messages'][-1]['content']
        assert all(m['role'] != 'system' for m in body['messages'][1:]), 'strict OpenAI/DeepSeek compatibility: system role only at index 0'
        if '谁更强' in user_msg:
            content = '这俩凑一块比挺硬凑的，非投一个我站老黄，至少不天天发推放炮。'
        elif '排查' in user_msg:
            content = (
                '端口占了基本就两步：\n'
                '1. 先看之前开着的黑框窗口是不是还挂在后台；\n'
                '2. 用 netstat -ano 找出占用进程号直接杀掉，别急着重装依赖，把进程清掉再重启通常就好了。'
            )
        else:
            content = '<think>顺手剥离标签</think><reply>很高兴为您服务！(笑) 还有什么我可以帮您的吗？</reply>'
        return httpx.Response(200, json={'choices': [{'message': {'content': content}}], 'usage': {'prompt_tokens': 80, 'completion_tokens': 30}})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid, sid = setup(client)
        r1 = client.post(f'/api/workspaces/{wid}/sessions/{sid}/chat', json={'content': '黄仁勋和马斯克谁更强？', 'request_id': uid()}).json()
        assert r1['debug']['persona_mode'] == 'v2_banter'
        assert r1['debug']['persona_version'] == 'v2-natural-v14'
        assert r1['debug']['response_posture'] is None
        assert r1['debug']['rewritten'] is False
        assert r1['debug']['ai_ism_hits'] == []
        reply_prompt = next(r for r in requests if 'response_format' not in r)['messages'][0]['content']
        assert '跟着对方这句的意思和节奏走' in reply_prompt
        assert '是A还是B' not in reply_prompt
        assert '本轮参考情景' not in reply_prompt
        assert '<think_character>' not in reply_prompt
        assert '企鹅搬家' not in reply_prompt

        # 实用排错带分点和较多字数时不得被误拦截改写，不为求助随机分配态度
        r2 = client.post(f'/api/workspaces/{wid}/sessions/{sid}/chat', json={'content': '端口报错怎么排查？', 'request_id': uid()}).json()
        assert r2['debug']['response_posture'] is None
        assert r2['debug']['rewritten'] is False
        assert 'netstat' in r2['message']['content']

        # 命中明显客服腔/演戏括号时才触发单次改写，并安全剥离偶发标签
        r3 = client.post(f'/api/workspaces/{wid}/sessions/{sid}/chat', json={'content': '给我讲个冷笑话', 'request_id': uid()}).json()
        assert r3['debug']['rewritten'] is True
        assert any(c['stage'] == 'reply_rewrite' for c in r3['debug']['calls'])
        assert '很高兴为您' not in r3['message']['content']
        assert len(r3['debug']['ai_ism_hits']) >= 3

        stored_msgs = client.get(f'/api/workspaces/{wid}/sessions/{sid}/messages').json()
        assert all('<think>' not in m['content'] and '<reply>' not in m['content'] for m in stored_msgs)


@pytest.mark.parametrize("requested_mode,expected_mode,version,prefix", [
    ("v1_calm", "v1_calm", "fixed-v0.3", "你叫余忆，是 AI，没有性别"),
    ("v2_banter", "v2_banter", "v2-natural-v14", "你叫余忆，是 AI，没有性别"),
    ("v2_direct", "v2_banter", "v2-natural-v14", "你叫余忆，是 AI，没有性别"),
])
def test_persona_modes_and_legacy_direct_migration(tmp_path, requested_mode, expected_mode, version, prefix):
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if 'response_format' in body:
            return httpx.Response(200, json={'choices': [{'message': {'content': '{"memories":[]}'}}]})
        return httpx.Response(200, json={'choices': [{'message': {'content': '好的，那我给你讲一个冷笑话。'}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid = client.post('/api/workspaces', json={'name': 'legacy-persona', 'strategy': 'lifecycle'}).raise_for_status().json()['id']
        sid = client.get(f'/api/workspaces/{wid}/sessions').json()[0]['id']
        saved = client.put('/api/settings', json={
            'provider': 'api',
            'persona_mode': requested_mode,
            'base_url': 'https://model.example/v1',
            'model': 'test-model',
            'api_key': 'placeholder-not-a-real-key',
            'json_mode': True,
        }).json()
        assert saved['persona_mode'] == expected_mode
        assert client.get('/api/settings').json()['persona_mode'] == expected_mode

        client.post(f'/api/workspaces/{wid}/sessions/{sid}/chat', json={'content': '你喜欢冷幽默吗？', 'request_id': uid()}).raise_for_status()
        current = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '接着聊'}).json()['id']
        url = f'/api/workspaces/{wid}/sessions/{current}/chat'
        client.post(url, json={'content': '讲个冷笑话', 'request_id': uid()}).raise_for_status()
        res = client.post(url, json={'content': '再来一个', 'request_id': uid()}).json()
        assert res['debug']['persona_mode'] == expected_mode
        assert res['debug']['persona_version'] == version
        assert res['debug']['scene'] is None
        assert [call['stage'] for call in res['debug']['calls']].count('reply') == 1
        assert 'reply_rewrite' not in [call['stage'] for call in res['debug']['calls']]
        messages = requests[-1]['messages']
        prompt = messages[0]['content']
        assert prompt.startswith(prefix)
        assert '你喜欢冷幽默吗' in prompt
        assert '本轮参考情景' not in prompt and '<think_character>' not in prompt
        assert [msg['content'] for msg in messages[1:]] == [
            '讲个冷笑话', '好的，那我给你讲一个冷笑话。', '再来一个'
        ]


def test_v2_cross_session_working_tail_and_scene_free_diplomacy_rewrite(tmp_path):
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode('utf-8'))
        requests.append(payload)
        if 'response_format' in payload:
            return httpx.Response(
                200,
                json={
                    'choices': [{'message': {'content': '{"memories":[]}'}}],
                    'usage': {'prompt_tokens': 12, 'completion_tokens': 8},
                },
            )
        sys_msg = payload['messages'][0]['content']
        if '口语去 AI 腔改写器' in sys_msg:
            content = '硬要分高下我偏马斯克一点，火箭回收实打实飞上天了。'
        elif '过去 24 小时其他窗口的聊天流水' in sys_msg:
            content = '还能是啥，刚不还问我马云和马斯克谁更强吗，转个窗口就把我当金鱼了？'
        else:
            content = '这俩各有千秋，谁强看你说的是哪方面。'
        return httpx.Response(
            200,
            json={
                'choices': [{'message': {'content': content}}],
                'usage': {'prompt_tokens': 20, 'completion_tokens': 18},
            },
        )

    transport = httpx.MockTransport(handler)
    with TestClient(create_app(tmp_path, transport=transport)) as client:
        wid, s1 = setup(client)
        # 哪怕提问不带预设关键词“谁更强”，端水和稀泥依然能被统一拦截改写
        res1 = client.post(
            f'/api/workspaces/{wid}/sessions/{s1}/chat',
            json={'content': '聊聊马云和马斯克', 'request_id': uid()},
        ).json()
        assert res1['debug']['rewritten'] is True
        assert '端水和稀泥外交腔' in res1['debug']['ai_ism_hits']
        assert '火箭回收' in res1['message']['content']

        before_s2_count = len(requests)
        s2 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '新窗口'}).json()['id']
        res2 = client.post(
            f'/api/workspaces/{wid}/sessions/{s2}/chat',
            json={'content': '我刚才问了你什么问题吗？', 'request_id': uid()},
        ).json()
        assert res2['debug']['recent_message_ids'] == []
        assert len(res2['debug']['cross_session_tail_ids']) == 2
        s2_reply_req = next(r for r in requests[before_s2_count:] if 'response_format' not in r)
        sys_prompt = s2_reply_req['messages'][0]['content']
        assert '过去 24 小时其他窗口的聊天流水' in sys_prompt
        assert '聊聊马云和马斯克' in sys_prompt
        assert '马云和马斯克' in res2['message']['content']


@pytest.mark.parametrize("text", [
    "你会打棒球吗",
    "那你接着讲个冷笑话",
    "刚才我在楼下碰到小周了",
    "那这俩你站谁",
    "今天先听我说，别给我建议",
    "压力测试时接口一直报错，怎么排查？",
])
def test_build_v2_messages_preserves_conversation_without_scene_scripts(text):
    recent = [
        {"role": "user", "content": "我最近在看冷幽默"},
        {"role": "assistant", "content": "要不要再听个冷笑话？"},
    ]
    messages = build_v2_messages(text, recent, "")
    assert messages[1:-1] == recent
    assert "跟着对方这句的意思和节奏走" in messages[0]["content"]
    assert "本轮参考情景" not in messages[0]["content"]
    assert "企鹅搬家" not in messages[0]["content"]
    assert "试探" not in messages[0]["content"]
    assert "对方正在追问你记不记得" not in messages[0]["content"]


def test_v2_repeated_question_includes_previous_answer_across_windows(tmp_path):
    prompts = []
    old_question = "你喜欢黑白电影吗"
    old_answer = "挺喜欢，尤其是用影子讲故事的。"

    def handler(request):
        payload = json.loads(request.content)
        messages = payload["messages"]
        if "response_format" in payload:
            answer = '{"memories":[]}'
        else:
            prompts.append(messages[0]["content"])
            answer = old_answer if messages[-1]["content"] == old_question else "嗯，我在。"
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid, first_session = setup(client)
        client.put("/api/settings", json={
            "provider": "api",
            "base_url": "https://model.example/v1",
            "model": "test-model",
            "persona_mode": "v2_banter",
        }).raise_for_status()

        def chat(session, content):
            return client.post(
                f"/api/workspaces/{wid}/sessions/{session}/chat",
                json={"content": content, "request_id": uid()},
            ).raise_for_status().json()

        saved = chat(first_session, old_question)
        for n in range(11):
            chat(first_session, f"聊点别的，第{n}条。")

        second_session = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "新窗口"}).json()["id"]
        for n in range(3):
            chat(second_session, f"这边先说些别的，第{n}条。")

        # old_question 已超出近 20 条跨窗流水，但重复提问匹配仍能将其原问原答一并补回
        reopened = chat(second_session, "你是喜欢黑白电影吗？")
        excerpt_ids = reopened["debug"]["cross_session_tail_ids"]
        assert len(excerpt_ids) == 22
        assert saved["message"]["id"] in excerpt_ids
        assert f"用户：{old_question}" in prompts[-1]
        assert f"余忆：{old_answer}" in prompts[-1]

        other_q = chat(second_session, "你是做什么的？")
        assert len(other_q["debug"]["cross_session_tail_ids"]) == 20
        assert saved["message"]["id"] not in other_q["debug"]["cross_session_tail_ids"]

        # 推进 2 天离开 24h 近窗后，跨窗原话清空并自然过渡到中期每日脚印
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 2}).raise_for_status()
        after_2d = chat(second_session, "你是喜欢黑白电影吗？")
        assert after_2d["debug"]["cross_session_tail_ids"] == []
        assert after_2d["debug"]["timeline_summary"]["mid_days"] == 1


@pytest.mark.parametrize("mode", ["v1_calm", "v2_banter"])
def test_identity_overrides_legacy_persona_and_preserves_compound_questions(mode, monkeypatch):
    provider = Provider(None, None)
    config = {"provider": "api", "persona_mode": mode}
    recent = [{"role": "assistant", "content": "按以前的设定，我是女生。"}]
    prompts = []

    def complete(workspace_id, request_id, stage, messages, config):
        prompts.append(messages)
        return "我是 AI，没有性别。故事可以从这里开始。"

    monkeypatch.setattr(provider, "complete", complete)
    for backend in ("demo", "api"):
        reply = provider.reply("w", "identity", "你是男的还是女的？", recent, "", [], {**config, "provider": backend})
        assert reply == "我是余忆，一个 AI，没有性别。"
        assert provider.pop_reply_meta("identity")["scene"] == "identity"
    assert prompts == []

    question = "你是真人吗？顺便讲个故事。"
    provider.reply("w", "compound", question, recent, "", [], config)
    messages, = prompts
    assert "是 AI，没有性别" in messages[0]["content"]
    assert "旧回答里的错误" in messages[0]["content"]
    assert messages[-1]["content"] == question


def test_vector_dominant_scoring_suppresses_broad_topic_noise_and_reindex_backfills(tmp_path):
    def fake_vec(text: str):
        if any(w in text for w in ("红色", "酒红")):
            return [1.0, 0.0, 0.0]
        if any(w in text for w in ("游戏", "通关")):
            return [0.28, 0.96, 0.0]  # 与红色夹角余弦 0.28（低于 0.35 死区，虽同属“兴趣”但不应误召回）
        return [0.0, 0.0, 1.0]

    def handler(request):
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            data = [{"index": idx, "embedding": fake_vec(t)} for idx, t in enumerate(body["input"])]
            return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": 10}})
        if "response_format" in body:
            text = json.loads(body["messages"][-1]["content"])["current_user_text"]
            if "红色" in text:
                mems = [{"key": "color", "content": "喜欢红色", "evidence_quote": text, "kind": "fact", "importance": 0.6, "topics": ["兴趣"]}]
            else:
                mems = []
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"memories": mems}, ensure_ascii=False)}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "收到。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid, s1 = setup(client)
        # 1) 先在未配向量模型时写入旧记忆（模拟已有老库：embedding_json 为 NULL）
        client.post(f"/api/workspaces/{wid}/sessions/{s1}/chat", json={"content": "我喜欢红色", "request_id": uid()}).raise_for_status()
        old_mem = client.get(f"/api/workspaces/{wid}/memories").json()[0]
        assert old_mem["embedding"] is None

        # 2) 配置 Embedding 并一键补算旧记忆向量
        client.put("/api/settings", json={
            "provider": "api",
            "base_url": "https://model.example/v1",
            "model": "test-chat",
            "embedding_base_url": "https://embed.example/v1",
            "embedding_model": "BAAI/bge-m3",
            "json_mode": True,
        }).raise_for_status()
        reindexed = client.post(f"/api/workspaces/{wid}/memories/reindex-embeddings", json={"force": False}).raise_for_status().json()
        assert reindexed == {"updated": 1, "skipped": 0, "total": 1, "model": "BAAI/bge-m3"}
        reindexed_again = client.post(f"/api/workspaces/{wid}/memories/reindex-embeddings", json={"force": False}).raise_for_status().json()
        assert reindexed_again["updated"] == 0 and reindexed_again["skipped"] == 1

        # 3) 聊“玩游戏”（虽同属粗大类“兴趣”，但有向量后由语义向量主导，绝不误拉“喜欢红色”）
        s2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "聊游戏"}).json()["id"]
        res_game = client.post(f"/api/workspaces/{wid}/sessions/{s2}/chat", json={"content": "每天玩游戏比上班舒服", "request_id": uid()}).raise_for_status().json()
        assert res_game["debug"]["selected_memories"] == []
        assert res_game["debug"]["retrieval_report"]["selector_mode"] == "vector"

        # 4) 聊“酒红”语义高度相近，准确召回“喜欢红色”
        res_red = client.post(f"/api/workspaces/{wid}/sessions/{s2}/chat", json={"content": "这件酒红大衣挺帅", "request_id": uid()}).raise_for_status().json()
        assert any("喜欢红色" in m["content"] for m in res_red["debug"]["selected_memories"])


def test_llm_memory_selector_picks_relevant_rejects_hallucinated_ids_and_recalls_archive(tmp_path):
    def handler(request):
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]
        if "response_format" in body and "记忆准入挑选员" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            q = payload["current_user_text"]
            active = payload["active_candidates"]
            archived = payload["archived_candidates"]
            if "上班" in q:
                work_ids = [m["id"] for m in active if "实习" in m["content"]]
                # 刻意掺入一个编造 ID，检验服务端白名单过滤
                resp = {"selected_ids": work_ids + ["hallucinated-fake-id"], "explicit_archive_ids": [], "reason": "上班无聊与实习任务多直接相关，排除无关的喜欢红色"}
            elif "那道菜" in q:
                arch_ids = [m["id"] for m in archived if "白切鸡" in m["content"]]
                resp = {"selected_ids": [], "explicit_archive_ids": arch_ids, "reason": "用户在追问归档过的餐馆菜品"}
            else:
                resp = {"selected_ids": [], "explicit_archive_ids": [], "reason": "无自然关联记忆"}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(resp, ensure_ascii=False)}}]})
        if "response_format" in body:
            text = json.loads(body["messages"][-1]["content"])["current_user_text"]
            mems = []
            if "红色" in text:
                mems.append({"key": "color", "content": "喜欢红色", "evidence_quote": text, "kind": "fact", "importance": 0.6, "topics": ["兴趣"]})
            elif "实习" in text:
                mems.append({"key": "intern", "content": "实习任务很重、感觉紧迫", "evidence_quote": text, "kind": "fact", "importance": 0.75, "topics": ["工作"]})
            elif "白切鸡" in text:
                mems.append({"key": "chicken", "content": "在巷子线下店吃过白切鸡", "evidence_quote": text, "kind": "episode", "importance": 0.2, "topics": ["饮食"]})
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"memories": mems}, ensure_ascii=False)}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "嗯，明白。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid, s1 = setup(client)
        client.put("/api/settings", json={
            "provider": "api",
            "base_url": "https://model.example/v1",
            "model": "test-chat",
            "llm_memory_selector": True,
            "json_mode": True,
        }).raise_for_status()
        assert client.get("/api/settings").json()["llm_memory_selector"] is True

        client.post(f"/api/workspaces/{wid}/sessions/{s1}/chat", json={"content": "我喜欢红色", "request_id": uid()}).raise_for_status()
        client.post(f"/api/workspaces/{wid}/sessions/{s1}/chat", json={"content": "最近实习任务很多，觉得很紧迫", "request_id": uid()}).raise_for_status()
        client.post(f"/api/workspaces/{wid}/sessions/{s1}/chat", json={"content": "午饭在巷子店吃了白切鸡", "request_id": uid()}).raise_for_status()

        # 推进 25 天让低重要度“白切鸡”自然归档
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 25}).raise_for_status()

        s2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "LLM语义挑选验证"}).json()["id"]
        # 1) 聊“上班无聊”：精准挑出“实习”，跳过“喜欢红色”，过滤编造 ID，且走 memory_select 阶段
        r1 = client.post(f"/api/workspaces/{wid}/sessions/{s2}/chat", json={"content": "感觉每天上班很无聊", "request_id": uid()}).raise_for_status().json()
        assert len(r1["debug"]["selected_memories"]) == 1
        assert "实习" in r1["debug"]["selected_memories"][0]["content"]
        assert r1["debug"]["retrieval_report"]["selector_mode"] == "llm_selector"
        assert any(c["stage"] == "memory_select" for c in r1["debug"]["calls"])

        # 2) “叫啥来着”也是明确追问，可由 LLM 挑选合规归档记录
        r2 = client.post(f"/api/workspaces/{wid}/sessions/{s2}/chat", json={"content": "上次巷子里那道菜叫啥来着？", "request_id": uid()}).raise_for_status().json()
        assert len(r2["debug"]["selected_memories"]) == 1
        assert "白切鸡" in r2["debug"]["selected_memories"][0]["content"]
        assert r2["debug"]["selected_memories"][0]["recalled_from_archive"] is True


def test_summarize_strips_embedding_vectors_from_llm_payload(monkeypatch):
    captured = []
    provider = Provider(None, None)

    def fake_complete(workspace_id, request_id, stage, messages, config, json_output=False):
        captured.append(messages[-1]["content"])
        return "精炼摘要"

    monkeypatch.setattr(provider, "complete", fake_complete)
    records = [{
        "id": "m1",
        "kind": "fact",
        "content": "喜欢红色",
        "topics": ["兴趣"],
        "importance": 0.6,
        "embedding": [0.123456] * 1024,
    }]
    out = provider.summarize("w1", "req1", records, {"provider": "api", "model": "test"})
    assert out == "精炼摘要"
    assert "embedding" not in captured[0]
    assert "0.123456" not in captured[0]
    assert "喜欢红色" in captured[0]


def test_request_ids_do_not_change_daily_chat_instructions(monkeypatch):
    captured = []
    provider = Provider(None, None)

    def complete(wid, rid, stage, messages, config):
        captured.append(messages)
        return "这事终于离你这么近了。"

    monkeypatch.setattr(provider, "complete", complete)
    for req in ("request-0", "request-7", "request-9", "request-10"):
        provider.reply("workspace", req, "下个月要准备报到了，有点紧张。", [], "", [], {"provider": "api"})
    assert len(captured) == 4 and all(messages == captured[0] for messages in captured)
    assert "唱反调" not in captured[0][0]["content"]
