#ifndef CLIMBTRICS_INTERFACE_H
#define CLIMBTRICS_INTERFACE_H

#include <stdint.h>
#include <stdbool.h>

/* ============================================================
 * CLIMBTRICS SHARED INTERFACE
 *
 * Shared by:
 *   - Wearable firmware
 *   - Raspberry Pi 5 hub
 *
 * Defines:
 *   - Device IDs
 *   - Sensor data structures
 *   - Wireless packet format
 *   - Commands
 *   - Status/error flags
 *   - Synchronization messages
 *   - Hub feedback/events
 * ============================================================ */


/* ============================================================
 * PROTOCOL
 * ============================================================ */

#define CLIMBTRICS_PROTOCOL_VERSION      1

#define CLIMBTRICS_MAX_WEARABLES         9

#define CLIMBTRICS_IMU_SAMPLE_RATE_HZ    104
#define CLIMBTRICS_EMG_SAMPLE_RATE_HZ    4000

#define CLIMBTRICS_FRAME_PERIOD_MS       50

#define CLIMBTRICS_MAX_PACKET_SIZE       512


/* ============================================================
 * DEVICE IDS
 * ============================================================ */

typedef enum
{
    CLIMBTRICS_NODE_HUB = 0,

    CLIMBTRICS_NODE_1 = 1,
    CLIMBTRICS_NODE_2 = 2,
    CLIMBTRICS_NODE_3 = 3,
    CLIMBTRICS_NODE_4 = 4,
    CLIMBTRICS_NODE_5 = 5,
    CLIMBTRICS_NODE_6 = 6,
    CLIMBTRICS_NODE_7 = 7,
    CLIMBTRICS_NODE_8 = 8,
    CLIMBTRICS_NODE_9 = 9

} climbtrics_node_id_t;


/* ============================================================
 * WEARABLE LOCATION
 * ============================================================ */

typedef enum
{
    WEARABLE_LOCATION_UNKNOWN = 0,

    WEARABLE_LEFT_FOREARM,
    WEARABLE_RIGHT_FOREARM,

    WEARABLE_LEFT_UPPER_ARM,
    WEARABLE_RIGHT_UPPER_ARM,

    WEARABLE_LEFT_THIGH,
    WEARABLE_RIGHT_THIGH,

    WEARABLE_LEFT_SHIN,
    WEARABLE_RIGHT_SHIN,

    WEARABLE_TORSO

} wearable_location_t;


/* ============================================================
 * STREAM TYPES
 * ============================================================ */

typedef enum
{
    STREAM_NONE = 0,

    STREAM_IMU,
    STREAM_EMG,
    STREAM_IMU_EMG,

    STREAM_STATUS,
    STREAM_SYNC,
    STREAM_COMMAND,
    STREAM_ACK

} stream_type_t;


/* ============================================================
 * DEVICE STATE
 * ============================================================ */

typedef enum
{
    DEVICE_STATE_OFF = 0,
    DEVICE_STATE_BOOTING,
    DEVICE_STATE_IDLE,
    DEVICE_STATE_PAIRING,
    DEVICE_STATE_CALIBRATING,
    DEVICE_STATE_READY,
    DEVICE_STATE_RECORDING,
    DEVICE_STATE_ERROR

} device_state_t;


/* ============================================================
 * STATUS FLAGS
 * ============================================================ */

#define STATUS_OK                   0x0000

#define STATUS_IMU_VALID            0x0001
#define STATUS_EMG_VALID            0x0002
#define STATUS_CALIBRATED           0x0004
#define STATUS_STREAMING            0x0008

#define STATUS_LOW_BATTERY          0x0010
#define STATUS_SENSOR_ERROR         0x0020
#define STATUS_BUFFER_OVERFLOW      0x0040
#define STATUS_PACKET_DROPPED       0x0080

#define STATUS_IMU_OVERFLOW         0x0100
#define STATUS_EMG_OVERFLOW         0x0200
#define STATUS_SYNC_ERROR           0x0400
#define STATUS_COMM_ERROR           0x0800


/* ============================================================
 * PACKET HEADER
 *
 * Every wearable -> hub packet starts with this.
 *
 * acquisition_timestamp_us is the SENSOR acquisition time,
 * not the time the hub receives the packet.
 * ============================================================ */

typedef struct
{
    uint8_t protocol_version;

    uint8_t node_id;

    uint8_t stream_type;

    uint8_t reserved;

    uint32_t sequence_number;

    uint64_t acquisition_timestamp_us;

    uint16_t sample_count;

    uint16_t status_flags;

    uint16_t payload_size;

} climbtrics_packet_header_t;


/* ============================================================
 * IMU SAMPLE
 *
 * Raw signed 16-bit sensor measurements.
 *
 * Scale factors are established during sensor configuration.
 * ============================================================ */

typedef struct
{
    int16_t accel_x;
    int16_t accel_y;
    int16_t accel_z;

    int16_t gyro_x;
    int16_t gyro_y;
    int16_t gyro_z;

} imu_sample_t;


/* ============================================================
 * IMU DATA PACKET
 *
 * Proposal specifies approximately four IMU samples per
 * transmitted IMU block.
 * ============================================================ */

#define IMU_SAMPLES_PER_PACKET 4

typedef struct
{
    climbtrics_packet_header_t header;

    imu_sample_t samples[
        IMU_SAMPLES_PER_PACKET
    ];

} imu_packet_t;


/* ============================================================
 * EMG SAMPLE
 *
 * Signed 16-bit ADC sample.
 * ============================================================ */

typedef int16_t emg_sample_t;


/* ============================================================
 * EMG DATA PACKET
 *
 * 4 kHz:
 *
 *      4000 samples/sec
 *      20 ms/block
 *
 *      = 80 samples/block
 * ============================================================ */

#define EMG_SAMPLES_PER_PACKET 80

typedef struct
{
    climbtrics_packet_header_t header;

    uint8_t channel_id;

    uint8_t reserved;

    emg_sample_t samples[
        EMG_SAMPLES_PER_PACKET
    ];

} emg_packet_t;


/* ============================================================
 * CALIBRATION
 * ============================================================ */

typedef struct
{
    float accel_bias_x;
    float accel_bias_y;
    float accel_bias_z;

    float gyro_bias_x;
    float gyro_bias_y;
    float gyro_bias_z;

    float emg_baseline;
    float emg_active_level;

} wearable_calibration_t;


/* ============================================================
 * WEARABLE STATUS
 * ============================================================ */

typedef struct
{
    climbtrics_packet_header_t header;

    uint8_t device_state;

    uint8_t wearable_location;

    uint16_t battery_mv;

    int8_t signal_strength_dbm;

    uint8_t reserved;

    uint32_t packets_sent;

    uint32_t packets_dropped;

    uint32_t buffer_overflows;

} wearable_status_packet_t;


/* ============================================================
 * HUB -> WEARABLE COMMANDS
 * ============================================================ */

typedef enum
{
    CMD_NONE = 0,

    CMD_PING,

    CMD_START_CALIBRATION,
    CMD_STOP_CALIBRATION,

    CMD_START_STREAM,
    CMD_STOP_STREAM,

    CMD_SYNC_TIME,

    CMD_GET_STATUS,

    CMD_RESET,

    CMD_SET_LOCATION

} wearable_command_t;


typedef struct
{
    climbtrics_packet_header_t header;

    uint8_t command;

    uint8_t target_node;

    uint16_t argument_size;

    uint32_t argument;

} wearable_command_packet_t;


/* ============================================================
 * COMMAND ACKNOWLEDGEMENT
 * ============================================================ */

typedef enum
{
    ACK_OK = 0,

    ACK_INVALID_COMMAND,
    ACK_INVALID_STATE,
    ACK_INVALID_ARGUMENT,

    ACK_SENSOR_ERROR,
    ACK_BUSY,
    ACK_INTERNAL_ERROR

} ack_status_t;


typedef struct
{
    climbtrics_packet_header_t header;

    uint32_t command_sequence_number;

    uint8_t command;

    uint8_t status;

    uint16_t reserved;

} ack_packet_t;


/* ============================================================
 * TIME SYNCHRONIZATION
 *
 * Hub periodically performs timing exchange with wearables
 * so that wearable timestamps can be mapped to hub time.
 * ============================================================ */

typedef struct
{
    climbtrics_packet_header_t header;

    uint64_t hub_send_time_us;

} sync_request_t;


typedef struct
{
    climbtrics_packet_header_t header;

    uint64_t hub_send_time_us;

    uint64_t wearable_receive_time_us;

    uint64_t wearable_send_time_us;

} sync_response_t;


/* ============================================================
 * HUB-SIDE SYNCHRONIZATION STATE
 * ============================================================ */

typedef struct
{
    int64_t clock_offset_us;

    uint32_t round_trip_time_us;

    uint64_t last_sync_time_us;

    bool synchronized;

} wearable_sync_state_t;


/* ============================================================
 * HUB-SIDE WEARABLE STATE
 * ============================================================ */

typedef struct
{
    uint8_t node_id;

    wearable_location_t location;

    device_state_t state;

    bool connected;

    uint16_t battery_mv;

    int8_t signal_strength_dbm;


    /* ---------------- Packet tracking ---------------- */

    uint32_t last_sequence_number;

    uint32_t packets_received;

    uint32_t packets_missed;


    /* ---------------- Synchronization ---------------- */

    wearable_sync_state_t sync;


    /* ---------------- Latest IMU ---------------- */

    imu_sample_t latest_imu;

    uint64_t latest_imu_timestamp_us;


    /* ---------------- Latest EMG ---------------- */

    emg_sample_t latest_emg;

    uint64_t latest_emg_timestamp_us;

} hub_wearable_state_t;


/* ============================================================
 * CAMERA
 * ============================================================ */

typedef struct
{
    uint32_t frame_number;

    uint64_t timestamp_us;

    uint16_t width;
    uint16_t height;

    float fps;

} camera_frame_info_t;


/* ============================================================
 * POSE LANDMARK
 * ============================================================ */

typedef struct
{
    float x;
    float y;
    float z;

    float confidence;

} pose_landmark_t;


/* MediaPipe pose currently gives 33 landmarks */

#define CLIMBTRICS_POSE_LANDMARKS 33


typedef struct
{
    uint64_t timestamp_us;

    bool detected;

    float confidence;

    pose_landmark_t landmarks[
        CLIMBTRICS_POSE_LANDMARKS
    ];

} pose_result_t;


/* ============================================================
 * CLIMBING HOLD
 * ============================================================ */

typedef enum
{
    HOLD_COLOR_UNKNOWN = 0,

    HOLD_RED,
    HOLD_BLUE,
    HOLD_GREEN,
    HOLD_YELLOW,
    HOLD_ORANGE,
    HOLD_PURPLE,
    HOLD_WHITE,
    HOLD_BLACK

} hold_color_t;


typedef struct
{
    uint32_t hold_id;

    hold_color_t color;

    int16_t center_x;
    int16_t center_y;

    int16_t width;
    int16_t height;

    float confidence;

} climbing_hold_t;


#define CLIMBTRICS_MAX_HOLDS 64


typedef struct
{
    uint64_t timestamp_us;

    uint16_t hold_count;

    climbing_hold_t holds[
        CLIMBTRICS_MAX_HOLDS
    ];

} hold_detection_result_t;


/* ============================================================
 * CAMERA MOTOR CONTROL
 *
 * Proposal:
 *
 *      pan  = approximately 180 degrees
 *      tilt = approximately 90 degrees
 * ============================================================ */

typedef enum
{
    MOTOR_AXIS_PAN = 0,
    MOTOR_AXIS_TILT

} motor_axis_t;


typedef enum
{
    MOTOR_STATE_IDLE = 0,
    MOTOR_STATE_MOVING,
    MOTOR_STATE_HOMING,
    MOTOR_STATE_ERROR

} motor_state_t;


typedef struct
{
    float pan_angle_deg;
    float tilt_angle_deg;

    float target_pan_deg;
    float target_tilt_deg;

    motor_state_t pan_state;
    motor_state_t tilt_state;

    bool pan_homed;
    bool tilt_homed;

} camera_mount_state_t;


/* ============================================================
 * AUDIO FEEDBACK
 * ============================================================ */

typedef enum
{
    AUDIO_CUE_NONE = 0,

    AUDIO_CUE_RELAX_GRIP,

    AUDIO_CUE_SHIFT_LEFT,
    AUDIO_CUE_SHIFT_RIGHT,

    AUDIO_CUE_LEFT_FOOT,
    AUDIO_CUE_RIGHT_FOOT,

    AUDIO_CUE_LEFT_HAND,
    AUDIO_CUE_RIGHT_HAND,

    AUDIO_CUE_HIPS_LEFT,
    AUDIO_CUE_HIPS_RIGHT,

    AUDIO_CUE_MOVE_UP,

    AUDIO_CUE_CONTINUE,

    AUDIO_CUE_CUSTOM

} audio_cue_t;


/* ============================================================
 * FEEDBACK CATEGORY
 *
 * Proposal categorizes feedback into:
 * hand, foot, leg, and arm recommendations.
 * ============================================================ */

typedef enum
{
    FEEDBACK_CATEGORY_NONE = 0,

    FEEDBACK_CATEGORY_HAND,
    FEEDBACK_CATEGORY_FOOT,
    FEEDBACK_CATEGORY_ARM,
    FEEDBACK_CATEGORY_LEG,
    FEEDBACK_CATEGORY_BODY

} feedback_category_t;


typedef struct
{
    uint64_t detection_timestamp_us;

    uint64_t playback_timestamp_us;

    audio_cue_t cue;

    feedback_category_t category;

    float confidence;

} feedback_event_t;


/* ============================================================
 * SESSION STATE
 * ============================================================ */

typedef enum
{
    SESSION_IDLE = 0,

    SESSION_CALIBRATING,

    SESSION_READY,

    SESSION_RECORDING,

    SESSION_STOPPING,

    SESSION_REVIEW,

    SESSION_ERROR

} session_state_t;


typedef struct
{
    uint32_t session_id;

    session_state_t state;

    uint64_t start_timestamp_us;

    uint64_t elapsed_time_us;

    uint32_t video_frames;

    uint32_t feedback_events;

    uint32_t total_sensor_packets;

    uint32_t total_missing_packets;

} climbtrics_session_t;


/* ============================================================
 * WEARABLE API
 *
 * Implemented by wearable firmware.
 * ============================================================ */

/*
 * Initialize MCU peripherals and sensors.
 */
bool wearable_init(void);


/*
 * Configure which body location this wearable represents.
 */
bool wearable_set_location(
    wearable_location_t location
);


/*
 * Perform IMU / EMG calibration.
 */
bool wearable_calibrate(void);


/*
 * Begin sensor acquisition.
 */
bool wearable_start_sampling(void);


/*
 * Stop sensor acquisition.
 */
void wearable_stop_sampling(void);


/*
 * Read one IMU sample.
 */
bool wearable_read_imu(
    imu_sample_t *sample
);


/*
 * Read one EMG sample.
 */
bool wearable_read_emg(
    emg_sample_t *sample
);


/*
 * Send a prepared packet to the hub.
 */
bool wearable_send_packet(
    const void *packet,
    uint16_t packet_size
);


/*
 * Process a command received from the hub.
 */
void wearable_process_command(
    const wearable_command_packet_t *command
);


/*
 * Get current wearable status.
 */
void wearable_get_status(
    wearable_status_packet_t *status
);


/*
 * Get wearable monotonic acquisition timestamp.
 */
uint64_t wearable_get_time_us(void);


/* ============================================================
 * HUB WEARABLE INTERFACE
 * ============================================================ */

/*
 * Initialize wireless communication with wearables.
 */
bool hub_wireless_init(void);


/*
 * Search for wearable devices.
 */
int hub_scan_wearables(void);


/*
 * Connect to a specific wearable.
 */
bool hub_connect_wearable(
    uint8_t node_id
);


/*
 * Disconnect wearable.
 */
void hub_disconnect_wearable(
    uint8_t node_id
);


/*
 * Send command to wearable.
 */
bool hub_send_command(
    uint8_t node_id,
    wearable_command_t command,
    uint32_t argument
);


/*
 * Process an incoming wearable packet.
 */
void hub_process_packet(
    const void *packet,
    uint16_t packet_size
);


/*
 * Synchronize wearable clock with hub.
 */
bool hub_sync_wearable(
    uint8_t node_id
);


/*
 * Get current wearable state.
 */
bool hub_get_wearable_state(
    uint8_t node_id,
    hub_wearable_state_t *state
);


/* ============================================================
 * HUB CAMERA INTERFACE
 * ============================================================ */

bool hub_camera_init(
    uint16_t width,
    uint16_t height,
    uint16_t fps
);


bool hub_camera_start(void);


void hub_camera_stop(void);


bool hub_camera_get_frame(
    void *frame,
    camera_frame_info_t *info
);


/* ============================================================
 * HUB COMPUTER VISION INTERFACE
 * ============================================================ */

bool hub_cv_init(void);


bool hub_detect_pose(
    const void *frame,
    pose_result_t *result
);


bool hub_detect_holds(
    const void *frame,
    hold_detection_result_t *result
);


/* ============================================================
 * HUB MOTOR INTERFACE
 * ============================================================ */

bool hub_motor_init(void);


bool hub_motor_home(void);


bool hub_motor_set_angle(
    motor_axis_t axis,
    float angle_deg
);


bool hub_motor_set_camera_position(
    float pan_deg,
    float tilt_deg
);


bool hub_motor_get_state(
    camera_mount_state_t *state
);


void hub_motor_stop(void);


/* ============================================================
 * HUB AUDIO INTERFACE
 * ============================================================ */

bool hub_audio_init(void);


bool hub_audio_connect(void);


bool hub_audio_play_file(
    const char *filename
);


bool hub_audio_play_cue(
    audio_cue_t cue
);


void hub_audio_stop(void);


/* ============================================================
 * HUB SESSION INTERFACE
 * ============================================================ */

bool hub_session_init(void);


bool hub_session_calibrate(void);


bool hub_session_start(void);


bool hub_session_stop(void);


session_state_t hub_session_get_state(void);


/* ============================================================
 * HUB DATA / LOGGING INTERFACE
 * ============================================================ */

bool hub_log_start(
    uint32_t session_id
);


bool hub_log_sensor_packet(
    const void *packet,
    uint16_t packet_size
);


bool hub_log_camera_frame(
    const void *frame,
    const camera_frame_info_t *info
);


bool hub_log_feedback_event(
    const feedback_event_t *event
);


void hub_log_stop(void);


/* ============================================================
 * HUB FEEDBACK INTERFACE
 * ============================================================ */

/*
 * Combine synchronized:
 *
 *      camera / pose
 *      IMU
 *      EMG
 *
 * and determine whether feedback should be generated.
 */
bool hub_generate_feedback(
    const pose_result_t *pose,
    const hub_wearable_state_t wearables[],
    uint8_t wearable_count,
    feedback_event_t *feedback
);


/* ============================================================
 * SYSTEM TIME
 * ============================================================ */

uint64_t hub_get_time_us(void);


/* ============================================================
 * ERROR CODES
 * ============================================================ */

typedef enum
{
    CLIMBTRICS_OK = 0,

    CLIMBTRICS_ERROR_INVALID_ARGUMENT,

    CLIMBTRICS_ERROR_NOT_INITIALIZED,

    CLIMBTRICS_ERROR_NOT_CONNECTED,

    CLIMBTRICS_ERROR_SENSOR,

    CLIMBTRICS_ERROR_COMMUNICATION,

    CLIMBTRICS_ERROR_TIMEOUT,

    CLIMBTRICS_ERROR_BUFFER_OVERFLOW,

    CLIMBTRICS_ERROR_CAMERA,

    CLIMBTRICS_ERROR_MOTOR,

    CLIMBTRICS_ERROR_AUDIO,

    CLIMBTRICS_ERROR_STORAGE,

    CLIMBTRICS_ERROR_INTERNAL

} climbtrics_error_t;


#endif /* CLIMBTRICS_INTERFACE_H */