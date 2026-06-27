import asyncio
from google import genai
import os

client = genai.Client()

async def main():
    stream = await client.aio.interactions.create(
        model='gemini-2.5-flash',
        input='Say hi',
        stream=True
    )
    async for event in stream:
        print('EVENT:', event)
        print('DIR:', dir(event))
        if hasattr(event, 'text'):
            print('text:', event.text)
        print('---')

asyncio.run(main())
