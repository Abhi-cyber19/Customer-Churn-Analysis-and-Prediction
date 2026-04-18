"""
run_all.py — Run all 6 tasks in sequence
"""
import subprocess
import sys

tasks = [
    "task1_data_preparation.py",
    "task2_split_data.py",
    "task3_feature_selection.py",
    "task4_model_selection.py",
    "task5_model_training.py",
    "task6_model_evaluation.py",
]

print("🚀 Running Customer Churn Analysis – All Tasks\n")
for task in tasks:
    print(f"\n{'='*60}")
    print(f"▶ Running {task}")
    print('='*60)
    result = subprocess.run([sys.executable, task], capture_output=False, text=True)
    if result.returncode != 0:
        print(f"❌ {task} failed with exit code {result.returncode}")
        sys.exit(1)

print("\n" + "="*60)
print("🎉 ALL TASKS COMPLETED SUCCESSFULLY!")
print("="*60)
print("\nFiles generated:")
import os
for f in sorted(os.listdir(".")):
    if f.endswith(('.csv', '.png', '.pkl', '.txt')) and f != 'requirements.txt':
        size = os.path.getsize(f)
        print(f"   ✅ {f} ({size/1024:.1f} KB)")
