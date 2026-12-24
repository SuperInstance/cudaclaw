// Memory alignment test to verify struct sizes match between CUDA C++ and Rust
// Checks the crate's own structs, the ones that are shared with the GPU

// Safe offset_of macro for packed structs
macro_rules! offset_of {
    ($ty:ty, $field:ident) => {{
        let uninit = std::mem::MaybeUninit::<$ty>::uninit();
        let ptr = uninit.as_ptr();
        unsafe {
            let field_ptr = std::ptr::addr_of!((*ptr).$field);
            (field_ptr as *const u8).offset_from(ptr as *const u8) as usize
        }
    }};
}

use cudaclaw::cuda_claw::{Command, CommandQueueHost};

#[cfg(test)]
mod alignment_tests {
    use super::*;

    #[test]
    fn test_command_size() {
        let size = std::mem::size_of::<Command>();
        println!("Command size: {} bytes", size);
        assert_eq!(size, 48, "Command struct must be 48 bytes to match CUDA");
    }

    #[test]
    fn test_command_alignment() {
        let align = std::mem::align_of::<Command>();
        println!("Command alignment: {} bytes", align);
        assert!(align >= 4, "Command must be at least 4-byte aligned");
    }

    #[test]
    fn test_command_field_offsets() {
        assert_eq!(offset_of!(Command, cmd_type), 0);
        assert_eq!(offset_of!(Command, id), 4);
        assert_eq!(offset_of!(Command, timestamp), 8);
        assert_eq!(offset_of!(Command, data_a), 16);
        assert_eq!(offset_of!(Command, data_b), 20);
        assert_eq!(offset_of!(Command, result), 24);
        assert_eq!(offset_of!(Command, batch_data), 28);
        assert_eq!(offset_of!(Command, batch_count), 36);
        assert_eq!(offset_of!(Command, _padding), 40);
        assert_eq!(offset_of!(Command, result_code), 44);
    }

    #[test]
    fn test_command_queue_size() {
        let size = std::mem::size_of::<CommandQueueHost>();
        println!("CommandQueueHost size: {} bytes", size);
        assert_eq!(
            size, 49192,
            "CommandQueueHost must be 49192 bytes to match CUDA"
        );
    }

    #[test]
    fn test_command_queue_alignment() {
        let align = std::mem::align_of::<CommandQueueHost>();
        println!("CommandQueueHost alignment: {} bytes", align);
        assert!(
            align >= 4,
            "CommandQueueHost should be at least 4-byte aligned"
        );
    }
}
