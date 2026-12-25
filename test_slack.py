from dotenv import load_dotenv
from slack_notifications import send_slack_message

load_dotenv()

send_slack_message(
    "Hello! Slack integration with AI Answer Verification System is working successfully."
)