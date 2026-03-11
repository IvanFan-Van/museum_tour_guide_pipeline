Compare different OCR Tool

1. glm-ocr

```bash
ollama run glm-ocr "Text Recognition: <path_to_image>"
```

## comment
very bad, often output random characters

2. deepseek-ocr


发现一个问题, 就是 glm-ocr 模型接收的参数大小有很大的限制, 如果输入图片很大的话会出现错误, 输入图片像素太小也会出现问题. 只有合适的大小和清晰度才能让 glm-ocr 模型正确工作

deepseek-ocr 可以很好的 handle 哪怕高像素的 (高 dpi) 的图像

```bash
ollama run deepseek-ocr "./page_10_300.png\n<|grounding|>Convert the document to markdown."
```

测试下来 mineru 效果最好, 最稳定

对文本进行分离:

方案1: 直接使用 prompt 将全部文本塞入并让模型进行分离
方案2: 对每一个句子进行语言分类, 然后后处理将其分离

# Quick Start
```python
from pipeline.pipeline import Pipeline

pipe = Pipeline(reuse_cache=True)
doc = pipe("example.pdf", output_folder="output")
```