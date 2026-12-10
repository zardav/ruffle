//! `flash.system.System` native methods

use crate::avm2::Error;
use crate::avm2::activation::Activation;
#[cfg(not(target_family = "wasm"))]
use crate::avm2::error::make_error_2017;
use crate::avm2::error::make_error_2018;
use crate::avm2::function::FunctionArgs;
use crate::avm2::parameters::ParametersExt;
use crate::avm2::value::Value;
use crate::avm2_stub_method;
#[cfg(not(target_family = "wasm"))]
use ruffle_common::sandbox::SandboxType;

/// Implements `flash.system.System.setClipboard` method
pub fn set_clipboard<'gc>(
    activation: &mut Activation<'_, 'gc>,
    _this: Value<'gc>,
    args: FunctionArgs<'_, 'gc>,
) -> Result<Value<'gc>, Error<'gc>> {
    // The following restrictions only apply to the plugin.
    // TODO: Check the type of event that triggered the function call.
    #[cfg(target_family = "wasm")]
    if false {
        return Err(crate::avm2::error::make_error_2176(activation));
    }

    let new_content = args.get_string_non_null(activation, 0, "text")?;
    activation
        .context
        .ui
        .set_clipboard_content(new_content.to_string());

    Ok(Value::Undefined)
}

pub fn exit<'gc>(
    activation: &mut Activation<'_, 'gc>,
    _this: Value<'gc>,
    _args: FunctionArgs<'_, 'gc>,
) -> Result<Value<'gc>, Error<'gc>> {
    avm2_stub_method!(activation, "flash.system.System", "exit");

    #[cfg(target_family = "wasm")]
    {
        Err(make_error_2018(activation))
    }
    #[cfg(not(target_family = "wasm"))]
    {
        if activation.context.deterministic {
            return Err(make_error_2018(activation));
        }

        let movie = activation.caller_movie_or_root();
        if !matches!(movie.sandbox_type(), SandboxType::LocalTrusted) {
            return Err(make_error_2017(activation));
        }

        // TODO: Actually quit.
        Err("Unsupported System.exit() was called".into())
    }
}
