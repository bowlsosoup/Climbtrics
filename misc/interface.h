#ifndef CLIMBTRICS_INTERFACE_H
#define CLIMBTRICS_INTERFACE_H

#include <stdint.h>
#include <stdbool.h>

#define PROTOCOL_VERSION 1
#define MAX_WEARABLES 9
#define IMU_SAMPLES_PER_PACKET 4
#define EMG_SAMPLES_PER_PACKET 80

typedef enum {
    STREAM_IMU = 0,
    STREAM_EMG,
    STREAM_STATUS,
    STREAM_COMMAND,
    STREAM_SYNC
} stream_type_t;

typedef enum {
    CMD_START_STREAM = 0,
    CMD_STOP_STREAM,
    CMD_CALIBRATE,
    CMD_GET_STATUS,
    CMD_SYNC_TIME,
    CMD_RESET
} wearable_command_t;

typedef struct {
    uint8_t version;
    uint8_t node_id;
    uint8_t stream_type;
    uint8_t flags;
    uint32_t sequence;
    uint64_t timestamp_us;
    uint16_t sample_count;
    uint16_t payload_size;
} packet_header_t;

typedef struct {
    int16_t ax, ay, az;
    int16_t gx, gy, gz;
    int16_t mx, my, mz;
} imu_sample_t;

typedef struct {
    packet_header_t header;
    imu_sample_t samples[IMU_SAMPLES_PER_PACKET];
} imu_packet_t;

typedef struct {
    packet_header_t header;
    int16_t samples[EMG_SAMPLES_PER_PACKET];
} emg_packet_t;

typedef struct {
    packet_header_t header;
    uint16_t battery_mv;
    int8_t rssi;
    uint32_t packets_sent;
    uint32_t packets_dropped;
} status_packet_t;

typedef struct {
    packet_header_t header;
    wearable_command_t command;
    uint32_t argument;
} command_packet_t;

typedef struct {
    int64_t clock_offset_us;
    uint32_t round_trip_us;
    bool synchronized;
} sync_state_t;

typedef struct {
    uint8_t node_id;
    bool connected;

    uint32_t last_sequence;
    uint32_t packets_received;
    uint32_t packets_missed;

    sync_state_t sync;

    imu_sample_t latest_imu;
    int16_t latest_emg;

} wearable_state_t;

/* Device synchronization */

typedef struct {
    int64_t clock_offset_us;
    uint32_t round_trip_time_us;
    uint64_t last_sync_time_us;
    bool synchronized;
} sync_state_t;

typedef struct {
    packet_header_t header;
    uint64_t hub_send_time_us;
} sync_request_t;

typedef struct {
    packet_header_t header;
    uint64_t hub_send_time_us;
    uint64_t wearable_receive_time_us;
    uint64_t wearable_send_time_us;
} sync_response_t;


/* Wearable */

bool wearable_init(void);

bool wearable_start_stream(void);

void wearable_stop_stream(void);

bool wearable_read_imu(imu_sample_t *sample);

bool wearable_read_emg(int16_t *sample);

bool wearable_send_packet(
    const void *packet,
    uint16_t size
);

void wearable_process_command(
    const command_packet_t *command
);

uint64_t wearable_get_time_us(void);

void wearable_process_sync(
    const sync_request_t *request,
    sync_response_t *response
);

/* Hub */

bool hub_init(void);

int hub_scan_wearables(void);

bool hub_connect_wearable(
    uint8_t node_id
);

bool hub_send_command(
    uint8_t node_id,
    wearable_command_t command,
    uint32_t argument
);

void hub_process_packet(
    const void *packet,
    uint16_t size
);

bool hub_sync_wearable(
    uint8_t node_id
);

bool hub_get_wearable_state(
    uint8_t node_id,
    wearable_state_t *state
);

uint64_t hub_get_time_us(void);

bool hub_sync_wearable(
    uint8_t node_id
);

int64_t hub_get_clock_offset(
    uint8_t node_id
);

/* Hub camera / CV */

bool hub_camera_init(void);

bool hub_get_frame(void *frame);

bool hub_detect_pose(
    const void *frame
);

bool hub_detect_holds(
    const void *frame
);


/* Hub motors */

bool hub_motor_init(void);

bool hub_motor_home(void);

bool hub_motor_set_position(
    float pan_deg,
    float tilt_deg
);


/* Hub audio */

bool hub_audio_init(void);

bool hub_audio_play(
    const char *filename
);


/* Session */

bool hub_session_start(void);

bool hub_session_stop(void);

#endif