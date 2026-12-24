import os
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv

load_dotenv()


def send_alert_email(subject: str, body: str):
    sender = os.getenv("ALERT_EMAIL_SENDER")
    password = os.getenv("ALERT_EMAIL_APP_PASSWORD")
    receiver = os.getenv("ALERT_EMAIL_RECEIVER")

    if not sender or not password or not receiver:
        print(f"[NOTIFIER - SIMULATION] Email credentials not set in .env.\nSubject: {subject}\nBody: {body}")
        return False

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = receiver
    msg.set_content(body)

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(sender, password)
            smtp.send_message(msg)
        print(f"[NOTIFIER] Alert email sent to {receiver}")
        return True
    except Exception as e:
        print(f"[NOTIFIER ERROR] Failed to send email: {e}")
        return False