import sys
import json
import os
from datetime import datetime

TASKS_FILE = os.path.expanduser('~/code_with_bhim/eng-copilot/logs/tasks.json')

def load_tasks():
    if not os.path.exists(TASKS_FILE):
        return []
    with open(TASKS_FILE, 'r') as f:
        return json.load(f)

def save_tasks(tasks):
    with open(TASKS_FILE, 'w') as f:
        json.dump(tasks, f, indent=4)

def add_task(description):
    tasks = load_tasks()
    tasks.append({
        "id": len(tasks) + 1,
        "description": description,
        "status": "pending",
        "created_at": datetime.now().isoformat()
    })
    save_tasks(tasks)
    print(f"Added task: {description}")

def list_tasks():
    tasks = load_tasks()
    for t in tasks:
        status = "[x]" if t['status'] == 'done' else "[ ]"
        print(f"{t['id']}. {status} {t['description']}")

def mark_done(task_id):
    tasks = load_tasks()
    for t in tasks:
        if t['id'] == int(task_id):
            t['status'] = 'done'
            print(f"Marked task {task_id} as done.")
            break
    save_tasks(tasks)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: tasks.py [add 'desc' | list | done <id>]")
    else:
        cmd = sys.argv[1]
        if cmd == "add" and len(sys.argv) > 2:
            add_task(sys.argv[2])
        elif cmd == "list":
            list_tasks()
        elif cmd == "done" and len(sys.argv) > 2:
            mark_done(sys.argv[2])
