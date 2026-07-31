from services.llm import get_llm_response

result = get_llm_response("In the pythagorean theorem, show how the two squares of a triangles side actually sum up to the biggest square", conversation_id=None)

print("REPLY:")
print(result["reply"])
print("\nMANIM SCRIPT:")
print(result["manim_script"])

with open("test_output.py", "w", encoding="utf-8") as f:
    f.write(result["manim_script"])