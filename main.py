import os
from openai import AsyncOpenAI
from dotenv import load_dotenv, find_dotenv
import json
from pathlib import Path
import asyncio

load_dotenv(find_dotenv(), override=True)

SYSTEM = """
你是一个中英文文本分离专家。给定一段中英文混合的 markdown 文本，请将其分割成连续的纯中文段落或纯英文段落或是图片链接。规则: 
- 纯中文段落: 仅包含汉字、标点(如，。！？)、数字(如果上下文为中文)，允许包含英文专有名词, 例如 (人们常说北京 (BeiJing) 是一个很好的地方)。
- 纯英文段落: 仅包含ASCII字母、空格、标点(如, . ! ?)、数字(如果上下文为英文, 允许包含部分中文专有名词)。
- 图片链接段落: 以"![图片描述](图片链接)"格式表示, 允许包含中文或英文描述, 但链接部分必须是有效的URL。
- 分离原则: 按自然边界(如空格、标点、语言切换点)分割，确保每个段落语义连贯(e.g., 不要拆分专有名词如"iPhone"或"北京Beijing"，但如果明显混合如"你好hello"则分开)。
- 如果有混合数字/符号，按上下文归属(e.g., "2023年hello" → "2023年"中文 + "hello"英文)。
- 输出严格为JSON格式: {"segments": [{"type": "chinese", "text": "完整中文文本"}, {"type": "english", "text": "完整英文文本"}, {"type": "image", "text": "完整图片链接"}]}。不要添加额外解释。

示例1: 
输入: "今天天气不错Today is sunny."
输出: {"segments": [{"type": "chinese", "text": "今天天气不错"}, {"type": "english", "text": "Today is sunny."}]}

示例2:
输入: "Hello世界, how are you? 我很好。"
输出: {"segments": [{"type": "english", "text": "Hello"}, {"type": "chinese", "text": "世界, "}, {"type": "english", "text": "how are you? "}, {"type": "chinese", "text": "我很好。"}]}

示例3:
输入: "![图片](http://example.com/image.png)这是一个图片链接。"
输出: {"segments": [{"type": "image", "text": "![图片](http://example.com/image.png)"}, {"type": "chinese", "text": "这是一个图片链接。"}]}

"""

print(f"Use Model {os.getenv('MODEL_NAME', '')}")

client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_API_BASE_URL")
)


def get_sentences(filename: str) -> list[str]:
    with open(filename, "r", encoding="utf-8") as f:
        sentences = f.readlines()
        sentences = [s for s in sentences if s.strip()]
        return sentences


async def separate_sentences(path: str | Path):
    filepath = Path(path)
    if not filepath.exists() or not filepath.is_file():
        print(f"File {filepath} does not exist or is not a file.")
        return
    sentences = get_sentences(str(filepath))

    async def process_sentence(sentence):
        try:
            response = await client.chat.completions.create(
                model="Qwen/Qwen3-8B",
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": f"输入: {sentence}\n输出:",
                    },
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            response_message = response.choices[0].message.content or "{}"
            return json.loads(response_message)
        except Exception as e:
            print(f"Error parsing response for sentence: {e}")
            return None

    results = await asyncio.gather(*(process_sentence(s) for s in sentences))
    results = [r for r in results if r is not None]

    with open(
        filepath.parent / f"{filepath.stem}_separated.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


async def main():
    for md_file in Path("output").rglob("**/*.md"):
        await separate_sentences(md_file)


if __name__ == "__main__":
    asyncio.run(main())
