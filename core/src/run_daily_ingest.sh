#!/bin/bash

# Get today's date in YYYYMMDD format
DATE=$(date +%Y%m%d)
LOG_DIR="core/logs"
LOG_FILE="${LOG_DIR}/ingest_${DATE}.log"

# Create the log directory if it doesn't exist
mkdir -p "${LOG_DIR}"

echo "Starting daily PDF ingestion at $(date)" > "${LOG_FILE}" 2>&1
echo "Log file: ${LOG_FILE}"

# Run the ingestion script
python3 core/src/ingest_pdfs.py >> "${LOG_FILE}" 2>&1

echo "Finished daily PDF ingestion at $(date)" >> "${LOG_FILE}" 2>&1

# Check the exit status of the python script
if [ $? -eq 0 ]; then
    echo "Ingestion completed successfully." | tee -a "${LOG_FILE}"
else
    echo "Ingestion failed. Check ${LOG_FILE} for details." | tee -a "${LOG_FILE}"
fi
