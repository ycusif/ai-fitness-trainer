from utils import calculate_angle


class BicepsCurl:
    """Biceps curl rep counter with simple, rule-based form checks.

    Form rules (thresholds calibrated on the sample videos in data/test_videos,
    side/diagonal camera view - adjust them for other camera angles):
      1. Elbow drift: the angle between torso and upper arm should stay small.
         A large angle means the elbow is swinging forward (using momentum).
      2. Incomplete curl: each curl should reach the top (elbow angle < 80).
    """

    ELBOW_DRIFT_ANGLE = 18      # degrees between torso and upper arm
    DRIFT_FRAMES = 5            # consecutive frames needed to flag drift
    CURL_TOP_ANGLE = 80         # a curl must go below this to be complete
    CURL_ATTEMPT_ANGLE = 115    # below this, the arm was really trying to curl
    REP_TOP_ANGLE = 65          # angle that counts a rep
    DOWN_ANGLE = 145            # angle that counts as arm lowered
    BAD_HOLD_FRAMES = 20        # keep a "bad" message visible for a moment

    def __init__(self):
        self.counter = 0
        self.stage = "down"
        self.last_angle = 180
        self.direction = None
        self.form_feedback = "Ready"
        self.form_status = "GOOD"

        self._drift_frames = 0
        self._bad_hold = 0
        self._bad_message = ""
        self._attempt_min = None   # lowest elbow angle in the current curl

    def _flag_bad(self, message):
        self._bad_message = message
        self._bad_hold = self.BAD_HOLD_FRAMES

    def process(self, landmarks, mp_pose):
        P = mp_pose.PoseLandmark

        def point(landmark):
            return [landmarks[landmark.value].x, landmarks[landmark.value].y]

        shoulder = point(P.RIGHT_SHOULDER)
        elbow = point(P.RIGHT_ELBOW)
        wrist = point(P.RIGHT_WRIST)
        hip = point(P.RIGHT_HIP)

        angle = calculate_angle(shoulder, elbow, wrist)
        upper_arm_angle = calculate_angle(hip, shoulder, elbow)

        # --- direction / rep counting -------------------------------------
        if angle < self.last_angle:
            self.direction = "up"
        elif angle > self.last_angle:
            self.direction = "down"

        if angle > self.DOWN_ANGLE:
            self.stage = "down"

        if (angle < self.REP_TOP_ANGLE
                and self.stage == "down"
                and self.direction == "up"):
            self.stage = "up"
            self.counter += 1

        # --- form check 1: elbow drift ------------------------------------
        if upper_arm_angle > self.ELBOW_DRIFT_ANGLE:
            self._drift_frames += 1
        else:
            self._drift_frames = 0

        if self._drift_frames >= self.DRIFT_FRAMES:
            self._flag_bad("Keep elbow close to body")

        # --- form check 2: incomplete curl --------------------------------
        if angle < self.DOWN_ANGLE:
            if self._attempt_min is None:
                self._attempt_min = angle
            else:
                self._attempt_min = min(self._attempt_min, angle)
        else:
            # arm is back down: the curl attempt just ended
            if (self._attempt_min is not None
                    and self.CURL_TOP_ANGLE < self._attempt_min < self.CURL_ATTEMPT_ANGLE):
                self._flag_bad("Curl higher")
            self._attempt_min = None

        # --- feedback ------------------------------------------------------
        if self._bad_hold > 0:
            self._bad_hold -= 1
            feedback = self._bad_message
            self.form_status = "BAD"
        else:
            self.form_status = "GOOD"
            if angle > 160:
                feedback = "Arm fully lowered"
            elif self.REP_TOP_ANGLE <= angle <= self.DOWN_ANGLE:
                feedback = "Curling"
            elif angle < self.REP_TOP_ANGLE:
                feedback = "Top position"
            else:
                feedback = "Good"

        self.last_angle = angle
        self.form_feedback = feedback

        return angle, self.counter, self.stage, feedback