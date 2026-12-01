# -*- coding: utf-8 -*-

"""Evaluate the Qwen3.5-35B-A3B base model on RSVQA-LRBEN with Transformers."""


import os
import json
import re
import gc
import torch
import unicodedata


from tqdm import tqdm
from PIL import Image

from collections import defaultdict


from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
)



# =====================================================
# PATH
# =====================================================


INPUT_FILE = None


IMAGE_ROOT = None


MODEL_PATH = None


OUTPUT_FILE = None



# =====================================================
# CONFIG
# =====================================================


MAX_NEW_TOKENS = 16


# 测试阶段
TEST_LIMIT = 0


PRINT_NUM = 10



# =====================================================
# TEXT PROCESS
# =====================================================


def clean_text(text):

    text = str(text or "")

    text = text.lower()


    text = unicodedata.normalize(
        "NFKC",
        text
    )


    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )


    text = re.sub(
        r"\s+",
        " ",
        text
    )


    return text.strip()



def parse_response(text):

    text = str(text)


    # 去掉thinking
    if "</think>" in text:

        text = text.split("</think>")[-1]


    return text.strip()



# =====================================================
# DATA
# =====================================================


def read_jsonl(path):

    data=[]


    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            if line.strip():

                data.append(
                    json.loads(line)
                )


    return data



def get_value(item, keys):

    for k in keys:

        if k in item and item[k]:

            return item[k]


    return ""



def get_image(item):

    return get_value(
        item,
        [
            "image",
            "image_path",
            "img",
            "filename"
        ]
    )



def get_question(item):

    q=get_value(
        item,
        [
            "text",
            "question",
            "prompt",
            "query"
        ]
    )


    q=q.replace(
        "<image>",
        ""
    )


    return q.strip()



def get_answer(item):

    return get_value(
        item,
        [
            "answer",
            "gt_answer",
            "ground_truth"
        ]
    )



def get_type(item):

    return get_value(
        item,
        [
            "question_type",
            "type",
            "category"
        ]
    ) or "unknown"



def resolve_image(path):

    if os.path.exists(path):

        return path


    filename=os.path.basename(path)


    candidate=os.path.join(
        IMAGE_ROOT,
        filename
    )


    if os.path.exists(candidate):

        return candidate


    return None



# =====================================================
# MODEL LOAD
# =====================================================


print("Loading processor...")


processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)



print("Loading Qwen3.5-35B-A3B...")


model = AutoModelForImageTextToText.from_pretrained(

    MODEL_PATH,

    torch_dtype=torch.bfloat16,

    device_map="auto",

    trust_remote_code=True

)



model.eval()


print("Model loaded successfully")



# =====================================================
# INFERENCE
# =====================================================


def inference(
    image_path,
    question
):


    image = Image.open(
        image_path
    ).convert("RGB")



    messages=[

        {

            "role":"user",

            "content":[

                {
                    "type":"image",
                    "image":image
                },


                {

                    "type":"text",

                    "text":
                    question
                    +
                    "\nAnswer only the final answer. "
                    "Do not explain."

                }

            ]

        }

    ]



    # Qwen3.5 chat template
    prompt = processor.apply_chat_template(

        messages,

        tokenize=False,

        add_generation_prompt=True,

        enable_thinking=False

    )



    inputs = processor(

        text=[prompt],

        images=[image],

        return_tensors="pt"

    )


    inputs={

        k:v.to(model.device)

        for k,v in inputs.items()

    }



    with torch.no_grad():


        outputs=model.generate(

            **inputs,

            max_new_tokens=MAX_NEW_TOKENS,

            do_sample=False,

            temperature=None,

            top_p=None,

            top_k=None

        )



    input_len = (
        inputs["input_ids"]
        .shape[-1]
    )



    generated_ids = outputs[

        0,

        input_len:

    ]



    answer = processor.decode(

        generated_ids,

        skip_special_tokens=True

    )



    return parse_response(answer)



# =====================================================
# EVALUATION
# =====================================================


def main():


    data = read_jsonl(
        INPUT_FILE
    )



    if TEST_LIMIT > 0:

        data=data[:TEST_LIMIT]



    print(
        "Samples:",
        len(data)
    )



    total=0

    correct=0



    type_stat=defaultdict(

        lambda:
        {
            "total":0,
            "correct":0
        }

    )



    with open(

        OUTPUT_FILE,

        "w",

        encoding="utf-8"

    ) as fout:



        for idx,item in enumerate(

            tqdm(data)

        ):


            img = resolve_image(

                get_image(item)

            )


            if img is None:

                continue



            question=get_question(item)

            gt=get_answer(item)



            pred=inference(

                img,

                question

            )



            flag=(

                clean_text(gt)

                ==

                clean_text(pred)

            )



            total+=1

            correct+=int(flag)



            t=get_type(item)


            type_stat[t]["total"]+=1

            type_stat[t]["correct"]+=int(flag)



            result=item.copy()


            result.update({

                "model":
                MODEL_PATH,


                "prediction":
                pred,


                "ground_truth":
                gt,


                "correct":
                flag

            })



            fout.write(

                json.dumps(

                    result,

                    ensure_ascii=False

                )
                +
                "\n"

            )



            if idx < PRINT_NUM:


                print("="*60)

                print(
                    "Question:",
                    question
                )

                print(
                    "GT:",
                    gt
                )

                print(
                    "Pred:",
                    pred
                )

                print(
                    "Correct:",
                    flag
                )



            gc.collect()

            torch.cuda.empty_cache()



    print("\nFinished")


    print(

        "Accuracy:",

        correct,

        "/",

        total,

        "=",

        correct/total if total else 0

    )



    print("\nBy Type:")


    for k,v in type_stat.items():

        print(

            k,

            v["correct"],

            "/",

            v["total"]

        )



if __name__=="__main__":

    main()


if __name__ == "__main__":
    from benchmark_cli import configure

    configure(globals(), {'INPUT_FILE': 'input', 'OUTPUT_FILE': 'output', 'IMAGE_ROOT': 'image-root', 'MODEL_PATH': 'base-model'})
    main()
