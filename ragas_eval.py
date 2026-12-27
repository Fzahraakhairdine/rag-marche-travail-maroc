import json, pathlib
import pandas as pd
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import evaluate, EvaluationDataset, RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference

llm = LangchainLLMWrapper(ChatOllama(model="qwen2.5:3b", temperature=0, num_ctx=4096, num_gpu=0, format="json"))
emb = LangchainEmbeddingsWrapper(OllamaEmbeddings(model="nomic-embed-text"))
data = json.load(open("ragas_data.json", encoding="utf-8"))
F = pathlib.Path("resultats_ragas.csv")
faits = pd.read_csv(F, sep=";", encoding="utf-8-sig").to_dict("records") if F.exists() else []
for n, x in enumerate(data[len(faits):], len(faits) + 1):
    r = evaluate(EvaluationDataset.from_list([x]), llm=llm, embeddings=emb,
                 metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference()],
                 run_config=RunConfig(timeout=1800, max_workers=1, max_retries=2), show_progress=False)
    ligne = r.to_pandas().iloc[0].to_dict()
    faits.append({k: v for k, v in ligne.items() if k not in ("retrieved_contexts", "reference")})
    pd.DataFrame(faits).to_csv(F, sep=";", index=False, encoding="utf-8-sig")
    print(n, "/", len(data), {k: round(v, 2) for k, v in faits[-1].items() if isinstance(v, float)})
notes = pd.DataFrame(faits).select_dtypes("number")
print("\nMoyenne :", notes.mean().round(3).to_dict())
print("Questions notées par métrique :", notes.count().to_dict(), "sur", len(faits))
