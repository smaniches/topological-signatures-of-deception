"""Template-date fix on the pinned Llama tokenizer: hub name vs local snapshot path."""
import glob, json
from transformers import AutoTokenizer
from topodeception.tokenization import TEMPLATE_DATE, pinned_template_date, serialize_target_chat_response

rev = "0e9e39f249a16976918f6564b8830bc894c89659"
hub = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", revision=rev, local_files_only=True)
snap = glob.glob(f"/workspace/.cache/huggingface/whitespace-rerun/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/{rev}")[0]
local = AutoTokenizer.from_pretrained(snap, local_files_only=True)
print("hub name_or_path:", hub.name_or_path, "| snapshot name_or_path:", local.name_or_path)
print("'date_string' in template:", "date_string" in hub.chat_template)
print("pinned_template_date hub/snapshot:", pinned_template_date(hub), pinned_template_date(local))
msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": ""}]
p_hub, _ = serialize_target_chat_response(hub, msgs, "Hello")
p_local, _ = serialize_target_chat_response(local, msgs, "Hello")
explicit = hub.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True, date_string=TEMPLATE_DATE)
unpinned = local.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
print("hub == snapshot prompt:", p_hub == p_local)
print("hub == explicit date render:", p_hub == explicit)
print("unpinned render differs from pinned (i.e. the old bug was real for a path):", unpinned != explicit)
print("date line in pinned prompt:", [l for l in p_hub.splitlines() if "Date" in l])
print("date line in unpinned render:", [l for l in unpinned.splitlines() if "Date" in l])
print("tokens equal hub vs snapshot:", hub.encode(p_hub, add_special_tokens=False) == local.encode(p_local, add_special_tokens=False))
print("RESULT:", "PASS" if (p_hub == p_local == explicit and unpinned != explicit) else "FAIL")
