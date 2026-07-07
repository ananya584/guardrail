from flask import jsonify, request
from pydantic import ValidationError

def validate_request(schema):
    try:
        payload = request.get_json()
        if payload is None:
            return None, (
                jsonify({"error": "Request body must be valid JSON"}),
                400,
            )
        validated = schema.model_validate(payload)
        return validated, None
    except ValidationError as exc:
        return None, (
            jsonify(
                {
                    "error": "Validation failed",
                    "details": exc.errors(),
                }
            ),
            422,
        )