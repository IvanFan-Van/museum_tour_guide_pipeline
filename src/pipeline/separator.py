import os
import re
from typing import Literal
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor
from .openai_client import client


class TextSegment(BaseModel):
    language: Literal["zh", "en", "other"]
    text: str


class SeparatedText(BaseModel):
    segments: list[TextSegment]

    @property
    def chinese(self) -> str:
        return "\n".join(
            segment.text for segment in self.segments if segment.language == "zh"
        )

    @property
    def english(self) -> str:
        return "\n".join(
            segment.text for segment in self.segments if segment.language == "en"
        )

    @property
    def other(self) -> str:
        return "\n".join(
            segment.text for segment in self.segments if segment.language == "other"
        )

    def get_by_language(self, lang: Literal["zh", "en", "other"]) -> str:
        return "\n".join(
            segment.text for segment in self.segments if segment.language == lang
        )


class SeparatorOutput(BaseModel):
    text: SeparatedText
    image_links: list[str]


class Separator:
    def __init__(self, system_prompt: str | None = None, max_workers: int = 4):
        self.system_prompt = r"""你是一个中英文文本分离专家。给定一段中英文混合的 markdown 文本，请将其分割成语义通顺的连续的纯中文段落以及纯英文段落。规则: 
    - 纯中文段落: 仅包含汉字、标点(如，。！？)、数字(如果上下文为中文)，允许包含英文专有名词, 例如 (人们常说北京 (BeiJing) 是一个很好的地方)。
    - 纯英文段落: 仅包含ASCII字母、空格、标点(如, . ! ?)、数字(如果上下文为英文, 允许包含部分中文专有名词)。
    - 分离原则: 按自然边界(如空格、标点、语言切换点)分割，确保每个段落语义连贯(e.g., 不要拆分专有名词如"iPhone"或"北京Beijing"，但如果明显混合如"你好hello"则分开)。
    - 如果有混合数字/符号，按上下文归属(e.g., "2023年hello" → "2023年"中文 + "hello"英文)。
    - 如果有段落不完整, 例如 "这是一个不完整的中文段落, " 则保留为一个段落以及保留其标点, 不要丢弃或是更改。
    - 输出严格为JSON格式: [{"language": "zh", "text": "完整中文文本"}, {"language": "en", "text": "完整英文文本"}]。不要添加额外解释。

示例1: 
输入: "今天天气不错Today is sunny."
输出: [{"language": "zh", "text": "今天天气不错"}, {"language": "en", "text": "Today is sunny."}]

示例2:
输入: "Hello\n你好\nhow are you? 你怎么样？"
输出: [{"language": "en", "text": "Hello\nhow are you?"}, {"language": "zh", "text": "你好\n你怎么样？"}]

示例3:
输入: "我喜欢iPhone和北京。I love my iPhone and Beijing."
输出: [{"language": "zh", "text": "我喜欢iPhone和北京。"}, {"language": "en", "text": "I love my iPhone and Beijing."}]

"""
        if system_prompt:
            self.system_prompt = system_prompt
        self.max_workers = max_workers

    def __call__(self, text: str) -> SeparatorOutput:
        image_links, cleaned_text = self._extract_images(text)
        sections = self._split_into_sections(cleaned_text)
        results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [
                executor.submit(self._separate_text, section) for section in sections
            ]
            results = [future.result() for future in futures]

        combined_result = self._combine_responses(results)
        return SeparatorOutput(text=combined_result, image_links=image_links)

    def detect_language(self, text: str) -> str:
        """
        Simplyly classify the input text as "zh", "en", "mixed", "other" or "unknown" based on the ratio of Chinese characters, English characters and other characters. This is a heuristic method and may not be accurate for all cases, but it can be used as a fallback when the model fails to separate the text.
        Returns:
        - "zh": if the text is mostly Chinese characters
        - "en": if the text is mostly English characters
        - "mixed": if the text contains a significant amount of both Chinese and English characters
        - "other": if the text contains mostly other characters (e.g. numbers, symbols, emojis) and very few Chinese or English characters
        - "unknown": if the text does not fit into any of the above categories (e.g. empty string, or a mix of Chinese, English and other characters without a clear majority)
        """
        zh_count = 0
        en_count = 0
        other_count = 0
        for char in text:
            t = self._char_type(char)
            if t == "zh":
                zh_count += 1
            elif t == "en":
                en_count += 1
            elif t == "number" or t == "punct":
                continue
            else:
                other_count += 1

        total_count = zh_count + en_count + other_count
        if total_count == 0:
            raise ValueError("No valid characters found in text")

        zh_ratio = zh_count / total_count
        en_ratio = en_count / total_count

        if zh_ratio == 0.0 and en_ratio == 0.0 and other_count > 0:
            return "other"
        elif zh_ratio == 0.0:
            return "en"
        elif en_ratio == 0.0:
            return "zh"
        elif zh_ratio > 0.0 and en_ratio > 0.0:
            return "mixed"
        else:
            return "unknown"

    def _extract_images(self, text: str) -> tuple[list[str], str]:
        """
        Args:
        - text: 输入的 markdown 文本
        Returns:
        - image_links: 提取到的图片链接列表
        - cleaned_text: 移除图片链接后的文本
        """
        pattern = r"!\[.*?\]\(.*?\)"
        return re.findall(pattern, text), re.sub(pattern, "", text)

    def _split_into_sections(self, text: str) -> list[str]:
        """
        将文本按 markdown header (e.g. # Header1, ## Header 2) 分割成段落，每个段落以 header 开头
        Args:
        - text: 输入的文本
        Returns:
        - sections: 分割后的段落列表
        """
        pattern = r"(?=^#+\s)"
        sections = re.split(pattern, text, flags=re.MULTILINE)
        return [s.strip() for s in sections if s.strip()]

    def _combine_responses(self, results: list[SeparatedText]) -> SeparatedText:
        """
        将多个 SeparationResponse 的结果合并成一个列表
        Args:
        - results: SeparationResponse 对象的列表
        Returns:
        - combined: 合并后的 TextSegment 列表
        """
        en_texts = []
        zh_texts = []
        other_texts = []
        for result in results:
            for item in result.segments:
                if item.language == "en":
                    en_texts.append(item.text.strip())
                elif item.language == "zh":
                    zh_texts.append(item.text.strip())
                elif item.language == "other":
                    other_texts.append(item.text.strip())

        return SeparatedText(
            segments=[
                TextSegment(language="en", text="\n".join(en_texts)),
                TextSegment(language="zh", text="\n".join(zh_texts)),
                TextSegment(language="other", text="\n".join(other_texts)),
            ]
        )

    def _separate_text(self, text: str) -> SeparatedText:
        try:
            return client.chat.completions.create(
                model=os.getenv("MODEL_NAME", "gpt-4o"),
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"输入: {text}\n输出:"},
                ],
                temperature=0.0,
                response_model=SeparatedText,
            )
        except Exception as e:
            print("Error:", e)
            return SeparatedText(segments=[])

    def separate(self, text: str) -> SeparatedText:
        """
        Simplified interface for separating text by language.
        Does not extract images or split by markdown sections.

        Use this method when working with pre-processed text blocks from OCR.

        Args:
            text: Plain text to separate

        Returns:
            SeparatedText with language-separated segments
        """
        if not text or not text.strip():
            return SeparatedText(segments=[])

        # Detect language first
        try:
            language = self.detect_language(text)
        except ValueError:
            # No valid characters found
            return SeparatedText(segments=[])

        # If single language, return directly without LLM call
        if language == "zh":
            return SeparatedText(segments=[TextSegment(language="zh", text=text)])
        elif language == "en":
            return SeparatedText(segments=[TextSegment(language="en", text=text)])
        elif language == "other":
            return SeparatedText(segments=[TextSegment(language="other", text=text)])
        elif language == "mixed":
            # Use LLM to separate mixed text
            return self._separate_text(text)
        else:
            # Unknown - treat as other
            return SeparatedText(segments=[TextSegment(language="other", text=text)])

    def _char_type(self, c: str) -> str:
        """返回单个字符的类型：zh / en / number / punct / other"""
        if len(c) != 1:
            return "错误：请输入单个字符"

        if "\u4e00" <= c <= "\u9fff":
            return "zh"
        if c.isascii() and c.isalpha():
            return "en"
        if c.isdigit():
            return "number"
        if c.isascii() and (
            c.isspace() or c in r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""
        ):
            return "punct"
        if not c.isascii():
            return "other"
        return "other"
