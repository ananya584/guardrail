FROM guardrail-session-ml:latest

WORKDIR /app

COPY . .

EXPOSE 8097

CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8097", "--timeout", "120", "app:app"]
