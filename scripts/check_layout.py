"""可选的全窗口布局检查；不调用模型、不修改真实聊天记录。"""
import argparse
import json
import re
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MEASURE = """() => ({
 width:innerWidth,height:innerHeight,
 rootHeight:document.documentElement.scrollHeight,
 rootWidth:document.documentElement.scrollWidth,
 composerBottom:document.querySelector('.composer-wrap').getBoundingClientRect().bottom,
 settingsBottom:document.querySelector('.sidebar-bottom').getBoundingClientRect().bottom,
 messagesHeight:document.querySelector('.messages').clientHeight,
 messagesScroll:document.querySelector('.messages').scrollHeight,
 scrollbar:getComputedStyle(document.querySelector('.messages')).scrollbarWidth
})"""


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:8766')
    args=parser.parse_args()
    synthetic=[{'role':'user' if i%2==0 else 'assistant','content':f'合成布局检查 {i}：这是一段用于验证长聊天布局的文字。'*5} for i in range(100)]
    results=[]
    with sync_playwright() as runtime:
        browser=runtime.chromium.launch(channel='chrome',headless=True)
        try:
            page=browser.new_page()
            page.route(re.compile(r'/api/workspaces/[^/]+/sessions/[^/]+/messages$'),lambda route:route.fulfill(json=synthetic))
            for width,height in [(1920,836),(1280,557),(900,600)]:
                page.set_viewport_size({'width':width,'height':height})
                page.goto(args.url,wait_until='networkidle')
                page.wait_for_selector('#messageInput:not([disabled])')
                measured=page.evaluate(MEASURE)
                assert measured['rootHeight']<=height,measured
                assert measured['rootWidth']<=width,measured
                assert measured['composerBottom']<=height,measured
                assert measured['settingsBottom']<=height,measured
                assert measured['messagesHeight']>0,measured
                assert measured['messagesScroll']>measured['messagesHeight'],measured
                assert measured['scrollbar']=='none',measured
                (ROOT/'artifacts').mkdir(exist_ok=True)
                page.screenshot(path=str(ROOT/'artifacts'/f'layout-{width}x{height}.png'))
                results.append(measured)
            target=ROOT/'artifacts'/'layout-check.json'
            target.parent.mkdir(exist_ok=True)
            target.write_text(json.dumps({'synthetic_messages':100,'model_calls':0,'checks':results},ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps(results,ensure_ascii=False))
        finally:
            browser.close()


if __name__=='__main__':
    main()
