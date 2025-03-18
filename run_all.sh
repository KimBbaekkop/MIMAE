#!/bin/bash

# # # 학습 실행
# for i in {1..6}; do
#     accelerate launch main.py -d /jhbak/add/config/config$i.yaml || true
# done

# # 추론 실행
# for i in {7..8}; do
#     accelerate launch main.py -d /jhbak/add/config/config$i.yaml -m inference -c best || true
# done

for i in {1..8}; do
    python main.py -d /jhbak/add/config/config$i.yaml || true
done

# 추론 실행
for i in {1..8}; do
    python main.py -d /jhbak/add/config/config$i.yaml -m inference -c best || true
done
