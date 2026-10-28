
import json

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_POST

from .model_service import generate_text


def home(request):
    return render(request, "generator/index.html")


@require_POST
def generate(request):
    try:
        data = json.loads(request.body)
        prompt = data.get("prompt", "").strip()

        if not prompt:
            return JsonResponse(
                {"error": "Please enter a prompt."},
                status=400
            )

        if len(prompt) > 500:
            return JsonResponse(
                {"error": "Please keep your prompt under 500 characters."},
                status=400
            )

        result = generate_text(prompt)

        return JsonResponse({"generated_text": result})

    except json.JSONDecodeError:
        return JsonResponse(
            {"error": "Invalid request data."},
            status=400
        )
    except Exception as error:
        print("Generation error:", error)
        return JsonResponse(
            {"error": "Text generation failed. Check the Django terminal."},
            status=500
        )
