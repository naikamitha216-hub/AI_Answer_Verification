import os
import json
import urllib.request
import urllib.error


def send_slack_message(message):
    """
    Sends a notification to the configured Slack channel.
    """

    webhook_url = os.getenv("SLACK_WEBHOOK_URL")

    if not webhook_url:
        print("Slack notification skipped: Webhook URL not configured.")
        return False

    payload = {
        "text": message
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            if response.status == 200:
                print("Slack notification sent successfully!")
                return True

    except urllib.error.HTTPError as error:
        print(f"Slack notification failed. HTTP error: {error.code}")

    except Exception as error:
        print(f"Slack notification failed: {error}")

    return False


def send_revaluation_alert(
    evaluation_id,
    question,
    max_marks,
    teacher_marks,
    ai_marks
):
    difference = abs(teacher_marks - ai_marks)

    message = f"""
🚨 *AI REVALUATION ALERT*

*Evaluation ID:* {evaluation_id}
*Question:* {question}
*Maximum Marks:* {max_marks}
*Teacher Marks:* {teacher_marks}
*AI Suggested Marks:* {ai_marks}
*Difference:* {difference}

*Decision:* REVALUATION RECOMMENDED

_System: AI-Assisted Second-Level Valuation and Revaluation Recommendation System_
"""

    return send_slack_message(message)


def send_evaluation_summary(evaluation_id, total_questions, revaluation_count):

    message = f"""
📊 *AI EVALUATION COMPLETED*

*Evaluation ID:* {evaluation_id}
*Total Questions:* {total_questions}
*Questions Requiring Revaluation:* {revaluation_count}

*Status:* Evaluation Completed
"""

    return send_slack_message(message)