"""Opt-in V16 terminal runner. Legacy main.py remains unchanged."""
import asyncio
import time
from adaptive import run_agent
from memory import ConversationMemory
from chat import stream_chat
from citations import get_cited_sources
from diagnostics import error_label


async def main():
    memory=ConversationMemory(max_turns=3,max_chars=3200); mode='auto'
    print('AI WEB SEARCH ENGINE V16 — WEB FIRST')
    print('/auto /quick /smart /deep | /web QUESTION | /chat QUESTION | /clear | exit')
    while True:
        try: text=input('\nYou: ').strip()
        except EOFError: break
        if not text: continue
        if text.casefold() in ('exit','quit'): break
        if text in ('/auto','/quick','/smart','/deep'):
            mode=text[1:]; print('Research mode:',mode); continue
        if text=='/clear': memory.clear(); print('Memory cleared.'); continue
        command,_,rest=text.partition(' ')
        if command in ('/web','/chat'):
            if not rest.strip(): print(f'Usage: {command} QUESTION'); continue
            text=rest.strip()
        elif text.startswith('/'):
            print('Unknown command.'); continue
        start=time.perf_counter()
        try:
            if command=='/chat':
                print('Route: direct (no internet retrieval)')
                answer=await stream_chat(text,memory.get_history(),on_token=lambda t:print(t,end='',flush=True)); print()
                memory.add_turn(text,answer); continue
            print('Route: web (no direct-answer fallback)')
            result=await run_agent(text,mode=mode,history=memory.get_history())
            print('\nAI:\n'+result['answer'])
            if result['verified']:
                cited=get_cited_sources(result['answer'],result['evidence'])
                print('\nCited live web sources:')
                for s in cited: print(f"[{s['id']}] {s['title']}\n{s['url']}")
                memory.add_turn(text,result['answer'],cited)
            elif result['verdict']=='CLARIFY': memory.add_turn(text,result['answer'])
            for issue in result['issues']: print('Issue:',issue)
            print('Verification:',result['verdict'],'| Logical LLM calls:',result['logical_llm_calls'],'| Rounds:',result['rounds'],'| Reranker:',result['evidence_backend'])
            for stage,seconds in result['timings'].items(): print(f'{stage:20}: {seconds:.2f}s')
        except Exception as exc: print('Request failed:',error_label(exc))
        finally: print(f'Total time: {time.perf_counter()-start:.2f}s')


if __name__=='__main__':
    try: asyncio.run(main())
    except KeyboardInterrupt: print('\nGoodbye!')
