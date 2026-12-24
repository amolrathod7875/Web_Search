"""Version 7 terminal UI. Reuses all V1–V6 research modules."""

import asyncio
import time

from agent import run_agent
from citations import get_cited_sources
from memory import ConversationMemory
from router import route_message, BUDGETS
from chat import stream_chat

HELP = """
Commands:
  /auto           Automatically choose research budget
  /quick          Limit web research to one round
  /smart          Limit web research to two rounds
  /deep           Limit web research to three rounds
  /web QUESTION   Force research (uses selected budget)
  /chat QUESTION  Force direct conversation (no web search)
  /clear          Clear this session's conversation memory
  /help           Show commands
  exit / quit     Exit
"""


async def handle_message(question, memory, mode='auto', forced_route=None):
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
    memory = ConversationMemory()
    mode = 'auto'
    print('-' * 60)
    print('AI WEB SEARCH ENGINE V7 — CONVERSATIONAL AGENT')
    print('-' * 60)
    print(HELP)
    while True:
        try:
            text = input('\nYou: ').strip()
        except EOFError:
            break
        if not text:
            continue
        if text.casefold() in ('exit', 'quit'):
            break
        if text in ('/auto', '/quick', '/smart', '/deep'):
            mode = text[1:]
            print('Research mode:', mode)
            continue
        if text == '/clear':
            memory.clear()
            print('Session memory cleared.')
            continue
        if text == '/help':
            print(HELP)
            continue
        forced_route = None
        command, _, rest = text.partition(' ')
        if command in ('/web', '/chat'):
            if not rest.strip():
                print(f'Usage: {command} QUESTION')
                continue
            forced_route = 'web' if command == '/web' else 'direct'
            text = rest.strip()
        elif text.startswith('/'):
            print('Unknown command. Use /help.')
            continue
        try:
            await handle_message(text, memory, mode, forced_route)
        except Exception as exc:
            print(f'\nRequest failed: {type(exc).__name__}: {exc}')


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('\nGoodbye!')
