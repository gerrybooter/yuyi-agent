import json
import pytest
from fastapi.testclient import TestClient
from yuyi.app import create_app
from yuyi.models import Candidate, ChatInput, MemoryEdit
from yuyi.provider import ProviderError
from yuyi.store import Store, uid
from yuyi.memory import strength, pack, format_memory_for_reply


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        yield client


def space(client,strategy='lifecycle'):
    workspace = client.post('/api/workspaces',json={'name':'测试空间','strategy':strategy}).json()
    session = client.get(f"/api/workspaces/{workspace['id']}/sessions").json()[0]
    return workspace['id'],session['id']


def send(client,wid,sid,text,request_id=None):
    return client.post(f'/api/workspaces/{wid}/sessions/{sid}/chat',json={'content':text,'request_id':request_id or uid()})


def seed(client,wid,sid,text,key='event',importance=.8,kind='episode',operation='add',target_id=None,topics=None):
    store = client.app.state.store
    mid = uid()
    with store.connect() as db:
        db.execute('INSERT INTO messages VALUES(?,?,?,?,?,?,?)',(mid,wid,sid,'user',text,store.now(wid),uid()))
    candidate = Candidate(key=key,content=text,evidence_quote=text,topics=topics if topics is not None else ['学习','情绪'],importance=importance,kind=kind,operation=operation,target_id=target_id)
    ids,_ = client.app.state.service.memory.ingest(wid,mid,[candidate])
    return ids[0],mid


def test_cross_session_habit_without_recent_history(client):
    wid,sid = space(client)
    assert send(client,wid,sid,'以后我倾诉烦恼时，希望你先听我说，别急着给建议。').status_code == 200
    new = client.post(f'/api/workspaces/{wid}/sessions',json={}).json()['id']
    response = send(client,wid,new,'最近面试的事让我心烦。').json()
    assert response['debug']['recent_message_ids'] == []
    assert any(m['kind']=='habit' for m in response['debug']['selected_memories'])
    assert '先听着' in response['message']['content']
    assert response['debug']['provider'] == 'demo'


def test_requests_are_idempotent_and_cannot_be_reused_for_other_text(client):
    wid,sid = space(client)
    key=uid()
    first=send(client,wid,sid,'我终于收到录取通知了，这件事很重要。',key).json()
    second=send(client,wid,sid,'我终于收到录取通知了，这件事很重要。',key).json()
    assert first['message']['id']==second['message']['id']
    assert second['cached']
    assert len(client.get(f'/api/workspaces/{wid}/sessions/{sid}/messages').json())==2
    assert send(client,wid,sid,'不同的消息',key).status_code==400


def test_spaces_and_sessions_are_isolated(client):
    a,sa=space(client); b,sb=space(client)
    memory_id,_=seed(client,a,sa,'我收到了重要录取通知。')
    assert client.get(f'/api/workspaces/{b}/memories/{memory_id}').status_code==404
    assert client.get(f'/api/workspaces/{b}/sessions/{sa}/messages').status_code==404
    response=send(client,b,sb,'你记得我的录取通知吗？').json()
    assert not response['debug']['selected_memories']


def test_only_user_quotes_can_be_sources(client):
    wid,sid=space(client)
    response=send(client,wid,sid,'你好，今天想聊一聊。').json()
    engine=client.app.state.service.memory
    with pytest.raises(ValueError):
        engine.ingest(wid,response['message']['id'],[Candidate(key='bad',content='伪事实',evidence_quote='伪事实')])
    user=client.app.state.store.one("SELECT id FROM messages WHERE session_id=? AND role='user'",(sid,))
    ids,warnings=engine.ingest(wid,user['id'],[Candidate(key='bad',content='用户住在东京',evidence_quote='东京')])
    assert not ids and warnings


def test_retrieval_and_repetition_do_not_reinforce(client):
    wid,sid=space(client)
    engine=client.app.state.service.memory
    memory_id,_=seed(client,wid,sid,'考试经历对我很重要。')
    original=engine.get(wid,memory_id)
    for _ in range(5): engine.retrieve(wid,'考试的经历')
    seed(client,wid,sid,'还是在说同一次考试的事情。',key='event')
    final=engine.get(wid,memory_id)
    assert final['retrieval_count']==5
    assert final['base_strength']==original['base_strength']
    assert final['strength_at']==original['strength_at']


def test_only_confirmed_distinct_events_reinforce(client):
    wid,sid=space(client);engine=client.app.state.service.memory
    memory_id,_=seed(client,wid,sid,'第一场考试，我希望先被倾听。')
    seed(client,wid,sid,'复述第一场考试。')
    seed(client,wid,sid,'第二场考试，我再次反馈需要倾听。')
    sources=client.app.state.service.detail(wid,memory_id)['sources']
    original=engine.get(wid,memory_id)['base_strength']
    engine.confirm_evidence(wid,memory_id,sources[0]['id'],'exam-1')
    engine.confirm_evidence(wid,memory_id,sources[1]['id'],'exam-1')
    assert engine.get(wid,memory_id)['base_strength']==original
    engine.confirm_evidence(wid,memory_id,sources[2]['id'],'exam-2')
    reinforced=engine.get(wid,memory_id)['base_strength']
    assert reinforced>original
    engine.confirm_evidence(wid,memory_id,sources[2]['id'],'exam-2')
    assert engine.get(wid,memory_id)['base_strength']==reinforced


def test_elapsed_time_and_maintenance_are_idempotent(client):
    wid,sid=space(client);engine=client.app.state.service.memory
    low,_=seed(client,wid,sid,'今天午饭吃了面。',key='lunch',importance=.1)
    high,_=seed(client,wid,sid,'终于拿到录取，这对我很重要。',key='admission',importance=.95)
    archived=engine.maintain(wid,14)
    assert low in archived and high not in archived
    anchor=engine.get(wid,high)['strength_at']
    assert engine.maintain(wid)==[]
    assert engine.get(wid,high)['strength_at']==anchor
    assert engine.get(wid,low)['content']=='今天午饭吃了面。'
    assert client.app.state.store.one('SELECT COUNT(*) AS n FROM messages WHERE workspace_id=?',(wid,))['n']==2


def test_explicit_correction_supersedes_but_preserves_history(client):
    wid,sid=space(client);engine=client.app.state.service.memory
    old,_=seed(client,wid,sid,'我长期喜欢咖啡。',key='drink')
    new,_=seed(client,wid,sid,'更正，我现在长期更喜欢茶。',key='drink',operation='correct',target_id=old)
    assert engine.get(wid,old)['status']=='superseded'
    assert engine.get(wid,new)['supersedes']==old
    context,chosen=engine.retrieve(wid,'长期喜欢喝什么？')
    assert old not in [m['id'] for m in chosen]
    with pytest.raises(ValueError): engine.edit(wid,old,MemoryEdit(status='active'))


def test_temporary_request_is_not_a_persistent_habit(client):
    wid,sid=space(client)
    send(client,wid,sid,'今天别急着给建议，先听我说。')
    assert not any(m['kind']=='habit' for m in client.get(f'/api/workspaces/{wid}/memories').json())


def test_budget_holds_whole_records(client):
    wid,sid=space(client);engine=client.app.state.service.memory
    for i in range(6):seed(client,wid,sid,'考试经历'+str(i)+'。'*100,key=str(i))
    context,chosen=engine.retrieve(wid,'考试经历',budget=850)
    assert len(context.encode())<=850
    assert 0<len(chosen)<6
    assert all(json.loads(line)['content'] for line in context.splitlines())


def test_summary_is_rebuilt_after_withdrawal_and_recent_window_resets(client):
    wid,sid=space(client,'summary')
    send(client,wid,sid,'我终于收到了录取通知，这件事很重要。')
    memory=client.get(f'/api/workspaces/{wid}/memories').json()[0]
    assert client.app.state.store.workspace(wid)['summary']
    client.patch(f"/api/workspaces/{wid}/memories/{memory['id']}",json={'status':'retracted'})
    response=send(client,wid,sid,'继续聊聊。').json()
    assert '录取' not in response['debug']['memory_context']
    assert response['debug']['recent_message_ids']==[]


def test_delete_card_preserves_raw_chat_but_excludes_it_from_generation(client):
    wid,sid=space(client)
    send(client,wid,sid,'我收到了录取通知，这很重要。')
    memory=client.get(f'/api/workspaces/{wid}/memories').json()[0]
    assert client.delete(f"/api/workspaces/{wid}/memories/{memory['id']}").status_code==200
    assert client.get(f'/api/workspaces/{wid}/sessions/{sid}/messages').json()
    response=send(client,wid,sid,'之前录取的事情，你记得吗？').json()
    assert response['debug']['memory_context']==''
    assert response['debug']['recent_message_ids']==[]


def test_same_edit_cannot_refresh_strength(client):
    wid,sid=space(client);engine=client.app.state.service.memory
    mid,_=seed(client,wid,sid,'我收到了重要录取通知。')
    before=engine.get(wid,mid)
    engine.edit(wid,mid,MemoryEdit(content=before['content'],importance=before['importance'],status='active'))
    assert engine.get(wid,mid)['strength_at']==before['strength_at']


def test_foreign_origin_cannot_change_settings(client):
    response=client.put('/api/settings',headers={'Origin':'https://unrelated.example'},json={'provider':'demo'})
    assert response.status_code==403


def test_demo_is_isolated_and_has_no_real_calls(client):
    result=client.post('/api/demo').json();wid=result['workspace']['id']
    assert '规则演示' in result['workspace']['name']
    assert client.get(f'/api/workspaces/{wid}/stats').json()['llm']['calls']==0
    assert client.get(f"/api/workspaces/{wid}/sessions/{result['session']['id']}/messages").json()==[]


def test_demo_followups_stay_offline_after_global_settings_change_and_restart(tmp_path):
    import httpx

    def fail_if_contacted(request):
        pytest.fail("an offline sample must never call a model")

    transport = httpx.MockTransport(fail_if_contacted)
    with TestClient(create_app(tmp_path, transport)) as first:
        first.put("/api/settings", json={
            "provider": "api", "base_url": "https://model.example/v1", "model": "chat",
            "embedding_model": "vectors", "llm_memory_selector": True, "digital_life_enabled": True,
        }).raise_for_status()
        demo = first.post("/api/demo").raise_for_status().json()
    wid, sid = demo["workspace"]["id"], demo["session"]["id"]
    with TestClient(create_app(tmp_path, transport)) as second:
        assert second.get("/api/settings").json()["provider"] == "api"
        result = send(second, wid, sid, demo["suggested_message"]).raise_for_status().json()
        assert result["debug"]["provider"] == "demo"
        assert result["debug"]["calls"] == []
        root = f"/api/workspaces/{wid}"
        assert second.post(root + "/digital-life/refresh", json={"force": True}).json()["action"] == "SKIPPED"
        assert second.post(root + "/memories/reindex-embeddings", json={}).status_code == 400
        second.post(root + "/maintenance", json={"advance_days": 90}).raise_for_status()
        q = send(second, wid, sid, "你还记得我之前说过的考试吗？").raise_for_status().json()
        assert "归档回溯" in q["debug"]["memory_context"]
        assert second.get(root + "/stats").json()["llm"]["calls"] == 0


def test_shared_emotion_does_not_make_unrelated_episodes_relevant(client):
    wid,sid=space(client)
    memory_id,_=seed(client,wid,sid,'上次考试失利让我很难过。',key='exam')
    _,chosen=client.app.state.service.memory.retrieve(wid,'今天面试让我紧张。')
    assert memory_id not in [m['id'] for m in chosen]


def test_exact_current_text_is_not_echoed_back_as_old_memory(client):
    wid,sid=space(client)
    text='我拿到了重要录取通知。'
    memory_id,_=seed(client,wid,sid,text,key='admission')
    _,chosen=client.app.state.service.memory.retrieve(wid,text)
    assert memory_id not in [m['id'] for m in chosen]


def test_tentative_habit_fades_out_if_unconfirmed_but_stabilizes_across_sessions(client):
    # 分支 A：单次软性吐槽（不含“以后”，也不含“今天”），7天后未再印证应自动归档淡出
    wid_a, s1_a = space(client)
    send(client, wid_a, s1_a, '你一上来列一二三建议我看着头大，我只是想吐槽。')
    habits_a = [m for m in client.get(f'/api/workspaces/{wid_a}/memories').json() if m['kind'] == 'habit']
    assert len(habits_a) == 1
    assert habits_a[0]['habit_mode'] == 'tentative'
    assert habits_a[0]['half_life_days'] == 5.0
    client.post(f'/api/workspaces/{wid_a}/maintenance', json={'advance_days': 7})
    faded = client.get(f"/api/workspaces/{wid_a}/memories/{habits_a[0]['id']}").json()['memory']
    assert faded['status'] == 'archived'

    # 分支 B：跨两次不同会话出现同类反馈，自动确认独立证据并升级为长期相处默契
    wid_b, s1_b = space(client)
    send(client, wid_b, s1_b, '一上来列一二三建议我看着头大，我只是想吐槽。')
    client.post(f'/api/workspaces/{wid_b}/maintenance', json={'advance_days': 3})
    s2_b = client.post(f'/api/workspaces/{wid_b}/sessions', json={'title': '第二次倾诉'}).json()['id']
    send(client, wid_b, s2_b, '工作好烦，别说教，我就是想吐个槽。')
    habits_b = [m for m in client.get(f'/api/workspaces/{wid_b}/memories').json() if m['kind'] == 'habit']
    assert len(habits_b) == 1
    assert habits_b[0]['habit_mode'] == 'confirmed'
    assert habits_b[0]['half_life_days'] >= 21.0
    client.post(f'/api/workspaces/{wid_b}/maintenance', json={'advance_days': 14})
    s3_b = client.post(f'/api/workspaces/{wid_b}/sessions', json={'title': '两周后'}).json()['id']
    reply = send(client, wid_b, s3_b, '最近论文进展不顺，心里好烦。').json()
    assert any(m['kind'] == 'habit' for m in reply['debug']['selected_memories'])


def test_poached_chicken_consolidation_and_archival_recall(client):
    wid, s1 = space(client)
    send(client, wid, s1, '今天午饭在一家有实力的线下店吃了白切鸡，比外卖强多了。')
    client.post(f'/api/workspaces/{wid}/maintenance', json={'advance_days': 5})
    s2 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '第五天'}).json()['id']
    send(client, wid, s2, '今晚加班太忙，晚饭又随便点了个外卖凑合。')
    client.post(f'/api/workspaces/{wid}/maintenance', json={'advance_days': 5})
    s3 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '第十天'}).json()['id']
    res3 = send(client, wid, s3, '今天中午还是忙得只能点外卖应付一口。').json()
    assert res3['debug']['consolidated_memory_ids']

    memories = client.get(f'/api/workspaces/{wid}/memories').json()
    impressions = [m for m in memories if m['kind'] == 'impression']
    assert len(impressions) == 1
    imp_detail = client.get(f"/api/workspaces/{wid}/memories/{impressions[0]['id']}").json()
    # 巩固印象必须同时关联 3 条原始对话依据，且保留堂食对比、不篡改早先原文
    assert len(imp_detail['sources']) == 3
    assert '堂食' in impressions[0]['content'] and '外卖' in impressions[0]['content']

    # 再过 15 天（累计 25 天）：单次白切鸡琐事已归档退出日常检索，而沉淀印象仍活跃
    client.post(f'/api/workspaces/{wid}/maintenance', json={'advance_days': 15})
    memories_after = client.get(f'/api/workspaces/{wid}/memories').json()
    chicken_ep = next(m for m in memories_after if '白切鸡' in m['content'] and m['kind'] == 'episode')
    assert chicken_ep['status'] == 'archived'

    # 1) 聊无关电影日常：既不注入饮食印象，也不翻白切鸡旧账
    s4 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '聊电影'}).json()['id']
    unrelated = send(client, wid, s4, '周末去电影院看了一部悬疑电影。').json()
    assert not unrelated['debug']['selected_memories']

    # 2) 聊加班没吃晚饭：注入隐式饮食牵挂，但不生硬捞出已归档的白切鸡单次记录
    s5 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '加班晚饭'}).json()['id']
    care_turn = send(client, wid, s5, '今晚加班晚饭又没着落了。').json()
    selected_kinds = {m['kind'] for m in care_turn['debug']['selected_memories']}
    assert 'impression' in selected_kinds
    assert chicken_ep['id'] not in {m['id'] for m in care_turn['debug']['selected_memories']}
    assert '[隐式相处分寸与牵挂' in care_turn['debug']['memory_context']

    # 3) 用户显式追问历史细节：穿透归档库准确找回“线下店白切鸡”原文卡片
    s6 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '追问旧事'}).json()['id']
    recall_turn = send(client, wid, s6, '你还记得我之前说过哪家午饭白切鸡好吃吗？').json()
    recalled_ids = {m['id'] for m in recall_turn['debug']['selected_memories'] if m['recalled_from_archive']}
    assert chicken_ep['id'] in recalled_ids
    assert '白切鸡' in recall_turn['message']['content']


def test_episode_admission_draw_is_reproducible_and_fades_to_zero():
    from yuyi.memory import episode_admission_draw, episode_admission_probability

    memory = {"id": "original", "memory_key": "chicken", "content": "线下店的白切鸡"}
    draws = [episode_admission_draw(str(seed), memory) for seed in range(1024)]
    rebuilt = {**memory, "id": "rebuilt"}
    assert draws == [episode_admission_draw(str(seed), rebuilt) for seed in range(1024)]
    assert episode_admission_probability(0.45) == 1.0
    assert episode_admission_probability(0.1917) == pytest.approx(0.0433333333)
    assert episode_admission_probability(0.18) == episode_admission_probability(0.178) == 0
    rates = [
        sum(draw < episode_admission_probability(retention) for draw in draws) / len(draws)
        for retention in (0.45, 0.315, 0.1917, 0.178)
    ]
    assert rates == pytest.approx([1.0, 0.5, 0.0433, 0.0], abs=0.04)


def test_episode_fade_at_chat_entry_and_explicit_recall(client, monkeypatch):
    from yuyi import memory

    wid, source_session = space(client)
    source = "今天午饭在那家线下店吃了白切鸡，比外卖强多了。"
    query = "今晚晚饭想吃点清淡的。"
    question = "你还记得我上次夸那家线下店的哪道菜吗？"
    card_id, _ = seed(client, wid, source_session, source, importance=0.235, topics=["饮食"])
    service = client.app.state.service
    engine = service.memory
    session = client.post(f"/api/workspaces/{wid}/sessions", json={}).json()["id"]

    # 在概率为 1 时，接近 1 的抽样值也能通过。
    monkeypatch.setattr(memory, "episode_admission_draw", lambda seed, card: 0.99)
    assert source in send(client, wid, session, query).json()["debug"]["memory_context"]
    client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 13}).raise_for_status()
    assert engine.get(wid, card_id)["status"] == "active"
    assert source not in send(client, wid, session, query).json()["debug"]["memory_context"]
    _, baseline_cards = engine.retrieve(wid, query)
    assert card_id in {card["id"] for card in baseline_cards}
    assert source in send(client, wid, session, question).json()["debug"]["memory_context"]

    seeds = []

    def low_draw(seed, card):
        if card["id"] == card_id:
            seeds.append(seed)
        return 0.02

    def fail_reply(*args, **kwargs):
        raise ProviderError("模拟回复失败")

    monkeypatch.setattr(memory, "episode_admission_draw", low_draw)
    request_id = uid()
    with monkeypatch.context() as failing:
        failing.setattr(service.provider, "reply", fail_reply)
        assert send(client, wid, session, query, request_id).status_code == 502
    turn = send(client, wid, session, query, request_id).json()
    assert len(seeds) == 2 and seeds[0] == seeds[1]
    assert source in turn["debug"]["memory_context"]
    selected = next(card for card in turn["debug"]["selected_memories"] if card["id"] == card_id)
    assert 0.04 < selected["admission_probability"] < 0.05
    retried = send(client, wid, session, query, request_id).json()
    assert retried["cached"] and retried["debug"] == turn["debug"]
    assert source not in send(client, wid, session, "刚看完一部悬疑电影。").json()["debug"]["memory_context"]

    client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 1}).raise_for_status()
    assert engine.get(wid, card_id)["status"] == "archived"
    assert source not in send(client, wid, session, query).json()["debug"]["memory_context"]
    recall = send(client, wid, session, question).json()["debug"]
    assert source in recall["memory_context"]
    assert any(card["id"] == card_id and card["recalled_from_archive"] for card in recall["selected_memories"])


def test_dual_column_memory_prompt_separates_implicit_and_explicit():
    records = [
        {'id': '1', 'kind': 'habit', 'content': '倾诉时先倾听', 'scope': '倾诉烦恼', 'emotion': '', 'event_time': None},
        {'id': '2', 'kind': 'episode', 'content': '拿到录取通知', 'scope': '', 'emotion': '开心', 'interaction_note': '一起庆祝', 'event_time': '上周', 'recalled_from_archive': False},
    ]
    formatted = format_memory_for_reply(records, budget=600)
    assert '[隐式相处分寸与牵挂' in formatted
    assert '[可参考的过往经历与事实' in formatted
    assert formatted.index('[隐式相处分寸与牵挂') < formatted.index('[可参考的过往经历与事实')
    assert len(formatted.encode('utf-8')) <= 600


def test_consolidation_uses_elapsed_time_and_one_vote_per_episode(client):
    wid, sid = space(client)
    engine = client.app.state.service.memory
    for i in range(3):
        session = client.post(f"/api/workspaces/{wid}/sessions", json={}).json()["id"]
        seed(client, wid, session, f"我去看了第{i}部电影", key=str(i), topics=["兴趣"])
    assert not engine.find_consolidation_candidates(wid)
    engine.maintain(wid, .5)
    seed(client, wid, sid, "第二次去看电影", key="second", topics=["兴趣"])
    seed(client, wid, sid, "说的就是第二次看电影", key="second", topics=["兴趣"])
    assert not engine.find_consolidation_candidates(wid)
    engine.maintain(wid, .5)
    seed(client, wid, sid, "第三次看电影", key="third", topics=["兴趣"])
    [(topic, episodes)] = engine.find_consolidation_candidates(wid)
    assert topic == "兴趣"
    assert [m["memory_key"] for m in episodes] == ["0", "second", "third"]


def test_explicit_recall_can_use_primary_source_with_weak_embedding(client):
    wid, sid = space(client)
    service = client.app.state.service
    engine = service.memory
    text = "午饭在巷子里吃了白切鸡。"
    mid, _ = seed(client, wid, sid, text, importance=.15, topics=["饮食"])
    with service.store.connect() as db:
        db.execute("UPDATE memories SET embedding_json='[0,1]',content='喜欢这道菜。' WHERE id=?", (mid,))
    engine.maintain(wid, 31)
    report = {}
    ctx, selected = engine.retrieve(wid, "你还记得我最早提到哪顿堂食午饭吗？",
                                   query_embedding=[1,0], report=report, for_reply=True)
    assert selected[0]["recalled_from_archive"]
    assert text in ctx and "用户当时原话" in ctx
    assert report["archive_checks"] == [{"id": mid, "raw_relevance": 0.0, "anchor": True, "eligible": True}]
    assert not engine.retrieve(wid, "今天午饭还没着落。", query_embedding=[1,0])[1]
    engine.edit(wid, mid, MemoryEdit(content="午饭实际吃的是米粉。"))
    ctx, _ = engine.retrieve(wid, "还记得哪顿午饭吗？", for_reply=True)
    assert "白切鸡" not in ctx and "米粉" in ctx


def test_reply_budget_and_hidden_impression_details():
    from yuyi.memory import pack_reply
    records = [
        {"id": "1", "kind": "impression", "topics": ["饮食"], "scope": "星砂路", "content": "在星砂路吃了白切鸡"},
        {"id": "2", "kind": "fact", "content": "去年参加比赛"},
    ]
    whole, kept = pack_reply(records)
    assert "饮食" in whole and "星砂路" not in whole and "白切鸡" not in whole
    assert len(kept) == 2
    for budget in (0, len(whole.encode()) - 1, len(whole.encode())):
        context, selected = pack_reply(records, budget)
        assert len(context.encode()) <= budget
        assert ("比赛" in context) == (records[1] in selected)
        assert ("饮食" in context) == (records[0] in selected)


def test_earliest_explicit_quote_precedes_recent_similar_meals_and_never_crosses_spaces(client):
    wid, sid = space(client)
    engine = client.app.state.service.memory
    other, other_sid = space(client)
    seed(client, other, other_sid, "午饭我吃了其他空间的东西。", topics=["饮食"])
    names = ["米粉", "烤鱼", "拌面"]
    for idx, food in enumerate(names):
        seed(client, wid, sid, f"午饭吃了{food}。", key=f"meal-{idx}", topics=["饮食"], importance=.1 + idx * .1)
        engine.maintain(wid, .05)
    engine.maintain(wid, 90)
    first, cards = engine.retrieve(wid, "最早跟你提过的午饭还记得吗？", for_reply=True)
    assert cards[0]["source_quote"] == "午饭吃了米粉。"
    assert len(cards) == 2 and "其他空间" not in first
    _, cards = engine.retrieve(wid, "还记得我上次的午饭吗？", for_reply=True)
    assert cards[0]["source_quote"] == "午饭吃了拌面。"
    casual = engine.prepare_llm_selector_candidates(wid, "今天午饭没着落。")
    assert not casual["archived_pool"]


def test_english_recall_does_not_anchor_on_article_or_partial_word():
    from yuyi.memory import _recall_anchor
    assert not _recall_anchor("Do you remember the tea?", {"content": "I joined the team."})
    assert _recall_anchor("Do you remember lunch?", {"content": "I ate rice for lunch."})


@pytest.mark.parametrize("change", ["delete_session", "delete_card", "retract", "edit", "correct"])
def test_changed_source_cannot_leak_from_impression(client, change):
    wid, first = space(client)
    service = client.app.state.service
    engine = service.memory
    send(client, wid, first, "周五我在星砂影院看了一部电影。").raise_for_status()
    original = engine.list(wid)[0]
    for text in ("周六换了家影院看电影。", "周日我去看了第二部电影。"):
        engine.maintain(wid, 2)
        other = client.post(f"/api/workspaces/{wid}/sessions", json={}).json()["id"]
        send(client, wid, other, text).raise_for_status()
    imp = next(m for m in engine.list(wid) if m["kind"] == "impression")
    assert "星砂影院" in imp["content"]
    with service.store.connect() as db:
        db.execute("UPDATE workspaces SET summary='星砂影院',summary_dirty=0 WHERE id=?", (wid,))
        db.execute("UPDATE memories SET embedding_json='[1,0]',interaction_note='星砂影院' WHERE id=?", (original["id"],))
    if change == "delete_session":
        service.delete_session(wid, first)
    elif change == "delete_card":
        engine.delete(wid, original["id"])
    elif change == "retract":
        engine.edit(wid, original["id"], MemoryEdit(status="retracted"))
    elif change == "edit":
        fixed = engine.edit(wid, original["id"], MemoryEdit(content="我在青石影院看电影。"))
        assert not fixed["embedding"] and not fixed["interaction_note"]
    else:
        seed(client, wid, other, "纠正一下，我去的是青石影院。", key="fixed",
             topics=["兴趣"], operation="correct", target_id=original["id"])

    assert not service.store.workspace(wid)["summary"]
    assert all(m["id"] != imp["id"] for m in engine.list(wid))
    assert any("周六" in m["content"] for m in engine.list(wid))
    for query in ("今天想找个电影看看。", "还记得之前看的电影吗？"):
        _, hits = engine.retrieve(wid, query)
        assert "星砂影院" not in format_memory_for_reply(hits)
        assert not any("星砂影院" in m["content"] for m in hits)
    engine.maintain(wid, 2)
    send(client, wid, other, "晚上看了部新电影。").raise_for_status()
    rebuilt = next(m for m in engine.list(wid) if m["kind"] == "impression")
    assert "星砂影院" not in rebuilt["content"]
    assert not service.store.rows("PRAGMA foreign_key_check")


def test_sqlite_migration_upgrades_legacy_v01_memories_table(tmp_path):
    import sqlite3
    db_file = tmp_path / 'legacy.sqlite3'
    conn = sqlite3.connect(db_file)
    conn.executescript("""
        CREATE TABLE workspaces (id TEXT PRIMARY KEY, name TEXT NOT NULL, strategy TEXT NOT NULL,
          user_id TEXT NOT NULL, companion_id TEXT NOT NULL, created_at TEXT NOT NULL,
          clock_days REAL NOT NULL DEFAULT 0, summary TEXT NOT NULL DEFAULT '', summary_dirty INTEGER NOT NULL DEFAULT 1);
        CREATE TABLE memories (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, kind TEXT NOT NULL,
          memory_key TEXT NOT NULL, content TEXT NOT NULL, topics TEXT NOT NULL, emotion TEXT NOT NULL,
          scope TEXT NOT NULL, importance REAL NOT NULL, confidence REAL NOT NULL, event_time TEXT,
          base_strength REAL NOT NULL, half_life_days REAL NOT NULL, strength_at TEXT NOT NULL,
          created_at TEXT NOT NULL, updated_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active',
          supersedes TEXT, retrieval_count INTEGER NOT NULL DEFAULT 0, last_retrieved TEXT);
    """)
    conn.close()
    upgraded = Store(db_file)
    cols = {r['name'] for r in upgraded.rows("PRAGMA table_info(memories)")}
    assert {'interaction_note', 'habit_mode', 'consolidated', 'embedding_json'}.issubset(cols)


def test_delete_workspace_cleans_demo_space_and_protects_last_one(client):
    demo = client.post('/api/demo').json()['workspace']
    workspaces_before = client.get('/api/workspaces').json()
    assert len(workspaces_before) == 2

    deleted = client.delete(f"/api/workspaces/{demo['id']}")
    assert deleted.status_code == 200
    assert deleted.json()['deleted'] is True

    workspaces_after = client.get('/api/workspaces').json()
    assert len(workspaces_after) == 1
    remaining_id = workspaces_after[0]['id']
    assert remaining_id != demo['id']

    # 最后一个空间不允许删除
    blocked = client.delete(f'/api/workspaces/{remaining_id}')
    assert blocked.status_code == 400
    assert '保留一个' in blocked.json()['detail']


def test_cross_session_tail_respects_24h_horizon_and_deletion_cutoff(client):
    ws = client.post('/api/workspaces', json={'name': '跨窗短期延续', 'strategy': 'lifecycle'}).json()
    wid = ws['id']
    s1 = client.get(f'/api/workspaces/{wid}/sessions').json()[0]['id']

    client.post(f'/api/workspaces/{wid}/sessions/{s1}/chat', json={'content': '我喜欢喝无糖冰美式，每次熬夜加班都会点。', 'request_id': 'tail-seed-01'}).raise_for_status()
    client.post(f'/api/workspaces/{wid}/sessions/{s1}/chat', json={'content': '马云和马斯克谁更强？', 'request_id': 'tail-query-01'}).raise_for_status()

    s2 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '新窗口二'}).json()['id']
    res2 = client.post(f'/api/workspaces/{wid}/sessions/{s2}/chat', json={'content': '我刚才问了你什么问题吗？', 'request_id': 'tail-query-02'}).json()
    assert res2['debug']['recent_message_ids'] == []
    assert len(res2['debug']['cross_session_tail_ids']) >= 2
    assert '马云和马斯克谁更强' in res2['message']['content']
    ordinary = send(client, wid, s2, '刚才我在楼下碰到小周了。').raise_for_status().json()
    assert '马云和马斯克谁更强' not in ordinary['message']['content']

    client.post(f'/api/workspaces/{wid}/maintenance', json={'advance_days': 3}).raise_for_status()
    s3 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '新窗口三'}).json()['id']
    res3 = client.post(f'/api/workspaces/{wid}/sessions/{s3}/chat', json={'content': '我刚才问了你什么问题吗？', 'request_id': 'tail-query-03'}).json()
    assert res3['debug']['cross_session_tail_ids'] == []

    s4 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '新窗口四'}).json()['id']
    client.post(f'/api/workspaces/{wid}/sessions/{s4}/chat', json={'content': '我今天还是点了一杯冰美式。', 'request_id': 'tail-query-04'}).raise_for_status()
    memories = client.get(f'/api/workspaces/{wid}/memories').json()
    assert memories
    client.delete(f"/api/workspaces/{wid}/memories/{memories[0]['id']}").raise_for_status()

    s5 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '新窗口五'}).json()['id']
    res5 = client.post(f'/api/workspaces/{wid}/sessions/{s5}/chat', json={'content': '我刚才聊了什么？', 'request_id': 'tail-query-05'}).json()
    assert res5['debug']['cross_session_tail_ids'] == []


def test_delete_session_cleans_foreign_keys_orphans_and_auto_creates_fallback(client):
    ws = client.post('/api/workspaces', json={'name': '删对话测试', 'strategy': 'lifecycle'}).json()
    wid = ws['id']
    s1 = client.get(f'/api/workspaces/{wid}/sessions').json()[0]['id']
    s2 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '保留的对话'}).json()['id']
    other_ws = client.post('/api/workspaces', json={'name': '另一空间', 'strategy': 'lifecycle'}).json()

    # s1 产生：孤立记忆 + 未闭环事项 + 共享习惯的第一条来源
    send(client, wid, s1, '明天要交开题报告，我今天超级紧张。').raise_for_status()
    send(client, wid, s1, '以后我倾诉烦恼时，希望你先听我说，别急着给建议。').raise_for_status()

    # s2 产生：共享习惯的第二条来源，且接收 recall_ledger 与主动消息投递
    send(client, wid, s2, '每次倾诉烦心事时，我希望你先听我说。').raise_for_status()
    client.post(f'/api/workspaces/{wid}/maintenance', json={'advance_days': 2}).raise_for_status()
    send(client, wid, s2, '今天面试的事又让我心烦。').raise_for_status()
    # 确认此时已生成中期脚印、mind_buffer 与 recall_ledger
    assert client.app.state.store.rows('SELECT * FROM timeline_footprints WHERE workspace_id=?', (wid,))
    assert client.app.state.store.rows('SELECT * FROM mind_buffer WHERE workspace_id=?', (wid,))
    assert client.app.state.store.rows('SELECT * FROM recall_ledger WHERE workspace_id=?', (wid,))

    # 跨空间删除必须 404
    assert client.delete(f"/api/workspaces/{other_ws['id']}/sessions/{s1}").status_code == 404

    # 删除 s1：应清理 s1 的消息、turns、mind_buffer、孤立记忆和受影响日期脚印，但保留 s2 共同支撑的习惯记忆
    deleted = client.delete(f'/api/workspaces/{wid}/sessions/{s1}').raise_for_status().json()
    assert deleted['deleted'] is True
    assert deleted['removed_messages'] >= 4
    assert deleted['removed_orphan_memories'] >= 1
    assert deleted['next_session']['id'] == s2
    assert [s['id'] for s in deleted['sessions']] == [s2]

    remaining_mems = client.get(f'/api/workspaces/{wid}/memories').json()
    assert not any('明天要交开题报告' in m['content'] for m in remaining_mems)
    habit_mems = [m for m in remaining_mems if m['kind'] == 'habit']
    assert habit_mems
    assert client.get(f"/api/workspaces/{wid}/memories/{habit_mems[0]['id']}").json()['sources']
    assert client.app.state.store.rows('SELECT * FROM mind_buffer WHERE workspace_id=? AND session_id=?', (wid, s1)) == []

    # 删除最后一个会话 s2 时，自动补建一个新的空白会话，保证空间始终可继续聊天
    deleted_last = client.delete(f'/api/workspaces/{wid}/sessions/{s2}').raise_for_status().json()
    assert deleted_last['deleted'] is True
    assert deleted_last['next_session']['id'] != s2
    assert deleted_last['next_session']['title'] == '新的聊天'
    assert len(deleted_last['sessions']) == 1
    assert client.get(f"/api/workspaces/{wid}/sessions/{deleted_last['next_session']['id']}/messages").json() == []


def test_multilingual_recall_cues_and_language_mirroring_prompts():
    from yuyi.memory import is_explicit_recall_query, topic_tags
    from yuyi.persona import build_v2_messages
    from yuyi.provider import PERSONA, EXTRACT_PROMPT

    assert is_explicit_recall_query("Do you still remember what I had for lunch?") is True
    assert is_explicit_recall_query("前に話したお店のこと覚えてる？") is True
    assert is_explicit_recall_query("Hello, nice weather today.") is False
    assert is_explicit_recall_query("Remember to buy the groceries.") is False
    assert is_explicit_recall_query("我家的猫叫什么来着？") is True
    assert "饮食" in topic_tags("I had poached chicken for lunch today.")
    assert "学习" in topic_tags("研究室の合格通知をもらえたよ")

    v2_msgs = build_v2_messages("Do you like oranges?", [], "", None)
    assert "same language as the user's latest message" in v2_msgs[0]["content"]
    assert "same language as the user's latest message" in PERSONA
    assert "same language as the user's utterance" in EXTRACT_PROMPT


def test_reinforcement_requires_time_gap_not_just_new_session(client):
    wid, s1 = space(client)
    send(client, wid, s1, '一上来列一二三建议我看着头大，我只是想吐槽。').raise_for_status()
    habit = next(m for m in client.get(f'/api/workspaces/{wid}/memories').json() if m['kind'] == 'habit')
    assert habit['habit_mode'] == 'tentative'
    initial_strength = habit['base_strength']

    # 立刻新开对话窗口（时间间隔 < 12 小时）重复相同反馈：不应触发独立强化，也不得升级为 confirmed
    s2 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '马上新开的窗口'}).json()['id']
    send(client, wid, s2, '工作好烦，别说教，我就是想吐个槽。').raise_for_status()
    after_immediate = client.get(f"/api/workspaces/{wid}/memories/{habit['id']}").json()['memory']
    assert after_immediate['habit_mode'] == 'tentative'
    assert after_immediate['base_strength'] == initial_strength

    # 即使留在同一个窗口，只要真实时间间隔 >= 12 小时（推进 +1 天），再次独立提及就应触发强化并升级
    client.post(f'/api/workspaces/{wid}/maintenance', json={'advance_days': 1}).raise_for_status()
    send(client, wid, s2, '项目好烦，别说教，一上来列建议真头大。').raise_for_status()
    after_gap = client.get(f"/api/workspaces/{wid}/memories/{habit['id']}").json()['memory']
    assert after_gap['habit_mode'] == 'confirmed'
    assert after_gap['base_strength'] > initial_strength


def test_per_turn_memory_traces_turn_debug_and_retry_endpoint(client):
    wid, s1 = space(client)
    send(client, wid, s1, '以后我倾诉烦恼时，希望你先听我说，别急着给建议。').raise_for_status()

    s2 = client.post(f'/api/workspaces/{wid}/sessions', json={'title': '多轮追踪测试'}).json()['id']
    r1 = send(client, wid, s2, '最近压力好大，心里很烦。').raise_for_status().json()
    r2 = send(client, wid, s2, '工作又堆在一起，真让人心烦。').raise_for_status().json()
    assert r1['turn_id'] and r2['turn_id'] and r1['turn_id'] != r2['turn_id']

    msgs = client.get(f'/api/workspaces/{wid}/sessions/{s2}/messages').raise_for_status().json()
    assistants = [m for m in msgs if m['role'] == 'assistant']
    assert len(assistants) == 2
    assert assistants[0]['turn_id'] == r1['turn_id']
    assert assistants[0]['used_memories_count'] >= 1
    assert assistants[0]['can_retry'] is False
    assert assistants[1]['turn_id'] == r2['turn_id']
    assert assistants[1]['used_memories_count'] >= 1
    assert assistants[1]['can_retry'] is True

    # 按 turn_id 精确查看早先一轮的调试信息
    d1 = client.get(f"/api/workspaces/{wid}/sessions/{s2}/debug?turn_id={r1['turn_id']}").raise_for_status().json()
    assert d1['turn_id'] == r1['turn_id']

    # 不允许重试非最后一轮
    bad_retry = client.post(f"/api/workspaces/{wid}/sessions/{s2}/turns/{r1['turn_id']}/retry")
    assert bad_retry.status_code == 400

    # 重试最后一轮：不重复写入用户消息，且生成新的助手消息
    old_asst_id = assistants[1]['id']
    retried = client.post(f"/api/workspaces/{wid}/sessions/{s2}/turns/{r2['turn_id']}/retry").raise_for_status().json()
    assert retried['turn_id'] == r2['turn_id']
    assert retried['message']['id'] != old_asst_id
    msgs_after = client.get(f'/api/workspaces/{wid}/sessions/{s2}/messages').raise_for_status().json()
    assert len([m for m in msgs_after if m['role'] == 'user']) == 2
    assert len([m for m in msgs_after if m['role'] == 'assistant']) == 2







