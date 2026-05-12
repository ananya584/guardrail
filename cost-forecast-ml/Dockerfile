FROM guardrail-session-ml:latest

WORKDIR /app

COPY . .

EXPOSE 8096

CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8096", "--timeout", "120", "app:app"]
