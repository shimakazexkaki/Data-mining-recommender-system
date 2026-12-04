import sys; sys.path.insert(0, "scripts")
import llm_rank as L, rank_data as rd
from transformers import AutoTokenizer
q = next(x for x in rd.load_questions(".", "val") if x["qid"] == "val-00533")
liked = rd.load_liked(".", [q["user_id"]]).get(q["user_id"], [])
attrs = rd.load_attrs(".", set(q["candidates"]) | {a for a, _ in liked}, "val")
msgs = L.build_prompt("b1", q, liked, attrs, {}, {}, 30)          # 就是 b1_b2_prompts_val-00533.txt 裡的 B1
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print(text[:300]); print("..."); print(text[-120:])
enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True)
print("tokens:", len(enc["input_ids"]), "| server 回報的是 1086")