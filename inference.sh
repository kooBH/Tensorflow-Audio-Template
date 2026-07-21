#!/bin/bash
VERSION=v0
DEVICE=cuda:0
CHKPT=/path/to/logs/chkpt/${VERSION}/bestmodel.weights.h5
INPUT=/path/to/noisy/wavs
OUTPUT=./output/${VERSION}

python ./inference.py -c ${VERSION} -m ${CHKPT} -i ${INPUT} -o ${OUTPUT} -d ${DEVICE}
