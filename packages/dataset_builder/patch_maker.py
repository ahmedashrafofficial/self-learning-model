import argparse
import json
from pathlib import Path
from packages.dataset_builder.distillation_pipeline import ask_teacher

def create_patch(stage_num: int, questions: list[str]):
    print(f"🛠️ CREATING EMERGENCY PATCH: Stage {stage_num}")
    print(f"Total Failed Questions: {len(questions)}")
    
    out_file = Path(f"data/datasets/stage_{stage_num}_exam_patch.jsonl")
    
    with open(out_file, "w", encoding="utf-8") as f:
        for i, question in enumerate(questions):
            print(f"\n🧠 Asking the Teacher Model for Question {i+1}/{len(questions)}...")
            teacher_prompt = (
                f"You are a master Polyglot Software Engineer. Solve the following question perfectly.\n"
                f"Identify the programming language implicitly requested by the question (e.g. C#, Dart, Python).\n"
                f"Output ONLY the raw code inside standard markdown blocks specifying the language.\n"
                f"Question: {question}"
            )
            
            answer = ask_teacher(teacher_prompt)
            if not answer:
                print("❌ Teacher failed to generate an answer. Skipping.")
                continue
                
            print(f"✅ Teacher Answer:\n{answer}\n")
            
            # Format into SFT ChatML dataset
            chatml = (
                f"<|im_start|>system\nYou are an expert coder.<|im_end|>\n"
                f"<|im_start|>user\n{question}<|im_end|>\n"
                f"<|im_start|>assistant\n{answer}<|im_end|>"
            )
            f.write(json.dumps({"text": chatml}) + "\n")
            
    print(f"✅ Patch saved to {out_file}")
    print(f"Ready for curriculum loop!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, required=True, help="The stage number for the patch (e.g. 16)")
    parser.add_argument("--q", type=str, help="The individual question the model failed on")
    parser.add_argument("--file", type=str, help="JSON file containing an array of multiple failed questions")
    args = parser.parse_args()
    
    if args.file:
        with open(args.file, "r") as f:
            qs = json.load(f)
        create_patch(args.stage, qs)
    elif args.q:
        create_patch(args.stage, [args.q])
    else:
        print("Must provide either --q or --file")
