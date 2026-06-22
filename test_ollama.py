import ollama

def test_stream():
    print("Testing ollama stream...")
    client = ollama.Client(host='http://localhost:11434')
    try:
        response = client.chat(
            model='qwen2.5-coder:1.5b',
            messages=[{'role': 'user', 'content': 'hello, just say hi and stop.'}],
            stream=True
        )
        for chunk in response:
            print(chunk['message']['content'], end='', flush=True)
        print("\n[Done]")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    test_stream()
