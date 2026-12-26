"""Compatibility alias; use python main.py for all future updates."""
import asyncio
from main import main

if __name__ == '__main__':
    try: asyncio.run(main())
    except KeyboardInterrupt: print('\nGoodbye!')
