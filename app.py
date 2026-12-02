import toga
from toga.style import Pack
from toga.style.pack import COLUMN

from .spam_predictor import predict_sms


class SpamSMSDetector(toga.App):

    def startup(self):
        main_box = toga.Box(
            direction=COLUMN,
            style=Pack(padding=10)
        )

        self.sms_input = toga.MultilineTextInput(
            placeholder="Enter your SMS message...",
            style=Pack(padding=10, height=100)
        )

        self.result = toga.Label(
            "",
            style=Pack(padding=10, font_size=12)
        )

        self.btn = toga.Button(
            "Check SMS",
            on_press=self.check_sms,
            style=Pack(padding=10)
        )

        main_box.add(self.sms_input)
        main_box.add(self.result)
        main_box.add(self.btn)

        self.main_window = toga.MainWindow(
            title=self.formal_name
        )

        self.main_window.content = main_box
        self.main_window.show()

    def check_sms(self, widget):

        message = self.sms_input.value

        if not message or not message.strip():
            self.result.text = "Please enter SMS!"
            return

        try:
            prediction, probability = predict_sms(message)

            if prediction == 1:
                self.result.text = (
                    "Result: SPAM\n"
                    f"Spam Probability: {probability[1]:.2%}"
                )

            else:
                self.result.text = (
                    "Result: HAM (NON SPAM)\n"
                    f"Ham Probability: {probability[0]:.2%}"
                )

        except Exception as e:
            self.result.text = f"Prediction error: {e}"


def main():
    return SpamSMSDetector()