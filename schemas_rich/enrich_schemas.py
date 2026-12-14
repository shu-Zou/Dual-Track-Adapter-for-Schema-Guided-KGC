"""
为各数据集的 Schema 生成经过 GPT 富化的关系定义。

与 REL adapter 训练格式的对应关系：
  训练：passage="relation: {name}: {gpt_def} | Context examples: [TEKGEN sentences]"
  推理：passage="relation: {name}: {enriched_gpt_def}"

程序使用 GPT 扩展 Schema CSV 中的原始定义，使其包含更丰富的语义描述，
并尽量贴近 adapter 训练数据的分布。

输入：schemas/{dataset}_schema.csv（关系名、原始定义）
输出：schemas_rich/{dataset}_schema_rich.json（关系名 → 富化定义）

API 密钥会从项目根目录的 .env 文件中自动加载。

在终端（cmd.exe）中运行：
  cd E:\workDocument_temp\26.3.19_大论文\Code-origin\EDC-original-code\edc
  D:\Anaconda\Anaconda\envs\edc\python.exe schemas_rich\enrich_schemas.py
"""

import csv
import json
import os
import time
import logging
from pathlib import Path
from typing import Dict

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── 加载 .env：采用与 kgc/utils/llm_utils.py 相同的处理方式 ──
def _load_env():
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and value and key not in os.environ:
                        os.environ[key] = value
        logger.info(f"Loaded environment from {env_path}")
    else:
        logger.warning(f".env not found at {env_path}")

_load_env()

# ── 可选使用 tqdm 显示进度条；未安装时回退为普通迭代器 ──
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, **kwargs):
        return iterable


DATASETS = ["rebel", "webnlg", "wiki-nre"]

ENRICHMENT_PROMPT = """You are a knowledge graph schema designer. Given a relation name and its original definition, expand it into a RICHER, more descriptive definition that a text embedding model can use to better match input texts to this relation.

Original relation: "{relation}"
Original definition: "{original_def}"

Requirements for the enriched definition:
1. Keep the same core meaning — do not change what the relation represents
2. Add semantic richness: describe what TYPES of entities are typically connected, what DOMAINS this relation appears in, and what TEXTUAL PATTERNS indicate its presence
3. Keep it to 1-2 sentences
4. Use natural language (not template-style "subject/object entity" phrasing)
5. Make it useful for embedding-based retrieval: a text about the relation's topic should have high cosine similarity with this definition

Enriched definition:"""


def load_schema(csv_path: str) -> Dict[str, str]:
    """读取 Schema CSV，并返回 ``{关系名: 关系定义}`` 字典。"""
    schema = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                rel = row[0].strip()
                definition = row[1].strip()
                if rel and definition:
                    schema[rel] = definition
    return schema


def enrich_schema(schema: Dict[str, str], dataset_name: str) -> Dict[str, str]:
    """使用 GPT-3.5 逐项扩充关系定义，调用失败时保留原始定义。"""
    import openai
    
    api_key = os.environ.get("OPENAI_KEY", os.environ.get("OPENROUTER_API_KEY", ""))
    if not api_key:
        raise RuntimeError("OPENAI_KEY or OPENROUTER_API_KEY not set! Check your .env file.")
    
    base_url = os.environ.get("OPENAI_BASE_URL", None)
    client = openai.OpenAI(api_key=api_key, base_url=base_url) if base_url else openai.OpenAI(api_key=api_key)
    
    enriched = {}
    # 保留 CSV 中的关系顺序，使生成的 JSON 便于与原始 Schema 对照。
    relations = list(schema.keys())
    logger.info(f"Enriching {dataset_name}: {len(relations)} relations")
    
    pbar = tqdm(relations, desc=f"  {dataset_name}", unit="rel")
    for relation in pbar:
        original_def = schema[relation]
        prompt = ENRICHMENT_PROMPT.format(relation=relation, original_def=original_def)
        
        try:
            response = client.chat.completions.create(
                model="gpt-6-sol",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.3,
            )
            rich_def = (response.choices[0].message.content or "").strip()
            if not rich_def:
                rich_def = original_def
        except Exception as e:
            logger.warning(f"  GPT failed for [{relation}]: {e}")
            rich_def = original_def
        
        enriched[relation] = rich_def
        pbar.set_postfix_str(f"{relation[:30]}...")
        
        # 轻量节流，避免连续请求过快触发 API 速率限制。
        if (pbar.n + 1) % 30 == 0:
            time.sleep(0.5)
    
    logger.info(f"  {dataset_name}: enriched {len(enriched)} relations")
    return enriched


def save_enriched(enriched: Dict[str, str], output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(enriched, f, ensure_ascii=False, indent=2)
    logger.info(f"  Saved → {output_path}")


def main():
    os.makedirs("schemas_rich", exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("Schema Enrichment: GPT-3.5 enhanced definitions for REL adapter")
    logger.info(f"Datasets: {DATASETS}")
    logger.info("=" * 60)
    
    for dataset in DATASETS:
        csv_path = f"schemas/{dataset}_schema.csv"
        if not os.path.exists(csv_path):
            logger.warning(f"  Schema not found: {csv_path}, skipping")
            continue
        
        schema = load_schema(csv_path)
        enriched = enrich_schema(schema, dataset)
        
        output_path = f"schemas_rich/{dataset}_schema_rich.json"
        save_enriched(enriched, output_path)
        
        # 每个数据集输出一个样例，便于快速检查富化结果是否合理。
        for rel in list(enriched.keys())[:1]:
            logger.info(f"  Example [{rel}]:")
            logger.info(f"    Original: {schema[rel][:100]}...")
            logger.info(f"    Enriched: {enriched[rel][:120]}...")
        
        time.sleep(0.5)
    
    logger.info("=" * 60)
    logger.info("Done! Enriched schemas saved to schemas_rich/")
    logger.info("  schemas_rich/rebel_schema_rich.json")
    logger.info("  schemas_rich/webnlg_schema_rich.json")
    logger.info("  schemas_rich/wiki-nre_schema_rich.json")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
