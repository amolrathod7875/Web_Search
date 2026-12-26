"""Canonical web-first terminal runner; legacy handle_message remains for compatibility."""

import asyncio
import time

from citations import get_cited_sources
from memory import ConversationMemory
from chat import stream_chat

HELP = """
Commands:
  /auto           Automatically choose research budget; allow one local repair
  /quick          Limit web research to one round; no local repair
  /smart          Limit web research to two rounds
  /deep           Limit web research to three rounds
  /deep QUESTION  Run one query in Deep mode (also /quick, /smart, /auto)
  /web QUESTION   Force research (also the default for ordinary questions)
  /chat QUESTION  Force direct conversation (no web search)
  /clear          Clear this session's conversation memory
  /help           Show commands
  exit / quit     Exit
"""


async def handle_message(question, memory, mode='auto', forced_route=None):
    # Legacy API is imported only for legacy callers; the terminal uses adaptive.
    from agent import run_agent
    from router import route_message, BUDGETS
    start = time.perf_counter()
    history = memory.get_history()
    decision = await route_message(question, history, forced_route)
    route = decision['route']
    print('Route:', route)

    if route in ('clarify', 'error'):
        answer = decision['clarification']
        print('\nAI:', answer)
        if route == 'clarify':
            memory.add_turn(question, answer)
        return

    if route == 'direct':
        print('\nAI:\n', end='', flush=True)
        answer = await stream_chat(
            question, history,
            on_token=lambda token: print(token, end='', flush=True),
        )
        print()
        memory.add_turn(question, answer)
    else:
        selected_mode = decision['mode'] if mode == 'auto' else mode
        print('Search mode:', selected_mode)
        print('Research question:', decision['query'])
        result = await run_agent(decision['query'], max_rounds=BUDGETS[selected_mode])
        print('\nAI:\n' + result['answer'])
        if result['verified']:
            cited = get_cited_sources(result['answer'], result['evidence'])
            print('\nCited sources:')
            for source in cited:
                print(f"[{source['id']}] {source['title']}\n{source['url']}")
            memory.add_turn(question, result['answer'], cited)
        else:
            print('\nVerification issues:')
            for issue in result['issues']:
                print('-', issue)
            # Keep the failure as conversational context, not an unverified draft.
            memory.add_turn(question, result['answer'])
        print('\nResearch rounds:', result['rounds'])
        print('Search queries:', len(result['queries']))
        print('Verification:', result['verdict'])
        for stage, elapsed in result['timings'].items():
            print(f'{stage:20}: {elapsed:.2f}s')
    print(f'\nTotal time: {time.perf_counter() - start:.2f}s')


async def main():
    from adaptive import run_agent as run_adaptive
    from diagnostics import error_label
    memory=ConversationMemory(max_turns=3,max_chars=3200); mode='auto'
    print('AI WEB SEARCH ENGINE — WEB FIRST')
    print('/auto /quick /smart /deep | /web QUESTION | /chat QUESTION | /clear | exit')
    while True:
        try: text=input('\nYou: ').strip()
        except EOFError: break
        if not text: continue
        if text.casefold() in ('exit','quit'): break
        if text in ('/auto','/quick','/smart','/deep'):
            mode=text[1:]; print('Research mode:',mode); continue
        if text=='/help': print(HELP); continue
        if text=='/clear': memory.clear(); print('Memory cleared.'); continue
        command,_,rest=text.partition(' ')
        query_mode=mode
        if command in ('/auto','/quick','/smart','/deep') and rest.strip():
            query_mode=command[1:]; text=rest.strip(); command='/web'
        elif command in ('/web','/chat'):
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
            result=await run_adaptive(text,mode=query_mode,history=memory.get_history())
            print('\nAI:\n'+result['answer'])
            if result['verified']:
                cited=get_cited_sources(result['answer'],result['evidence'])
                print('\nCited live web sources:')
                for s in cited: print(f"[{s['id']}] {s['title']}\n{s['url']}")
                memory.add_turn(text,result['answer'],cited)
            elif result['verdict']=='CLARIFY': memory.add_turn(text,result['answer'])
            for issue in result['issues']: print('Issue:',issue)
            if result.get('recovery_error'): print('Recovery diagnostic:',result['recovery_error'])
            for audit in result.get('attempt_history',[]):
                print(f"Review {audit['round']}.{audit['attempt']}: {audit['accepted_units']}/{audit['draft_units']} units accepted")
            print('Verification:',result['verdict'],'| Logical LLM calls:',result['logical_llm_calls'],'| Rounds:',result['rounds'],'| Reranker:',result['evidence_backend'])
            for stage,seconds in result['timings'].items(): print(f'{stage:20}: {seconds:.2f}s')
        except Exception as exc: print('Request failed:',error_label(exc))
        finally: print(f'Total time: {time.perf_counter()-start:.2f}s')


if __name__=='__main__':
    try: asyncio.run(main())
    except KeyboardInterrupt: print('\nGoodbye!')
