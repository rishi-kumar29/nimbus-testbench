from genai_evalkit.tokenizer.gpt4 import GPT4Tokenizer
import pandas as pd

tokenizer = GPT4Tokenizer()

def get_token_count(text: str) -> int:
    return len(tokenizer.encode(text))

def get_api_cost(prompt: str, response: str, input_token_cost: float, output_token_cost: float) -> float:
    input_token_cost /= 1000
    output_token_cost /= 1000
    return (get_token_count(prompt) * input_token_cost +
            get_token_count(response) * output_token_cost)

def token_cost_analysis(prompt: str, response: str, input_cost: float = 0.001, output_cost: float = 0.012) -> pd.DataFrame:
    input_tokens = get_token_count(prompt)
    output_tokens = get_token_count(response)
    api_cost = get_api_cost(prompt, response, input_cost, output_cost)

    return pd.DataFrame([{
        "Prompt": prompt,
        "Response": response,
        "Input Tokens": input_tokens,
        "Output Tokens": output_tokens,
        "Total Tokens": input_tokens + output_tokens,
        "API Cost ($)": round(api_cost, 4)
    }])

if __name__ == "__main__":
    prompt = "What is the capital of France?"
    response = "The capital of France is Paris."
    df = token_cost_analysis(prompt, response)
    print(df['Input Tokens'])
    print(df['Output Tokens'])
    print(df['Total Tokens'])
