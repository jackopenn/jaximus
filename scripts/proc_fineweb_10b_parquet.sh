# usage: scripts/proc_fineweb_10b_parquet.sh <parquet_dir> <output_dir>
python "scripts/parquet_to_array_records.py" \
  --input_dir "${1:?parquet input dir}" \
  --output_path "${2:?array_record output dir}" \
  --tokenizer gpt2
#   --text_column text \
#   --num_procs 8 \
#   --batch_size 8192
