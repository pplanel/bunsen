//! [`impl_cyclic_module_struct`]: `Module` for a struct on a cycle of module
//! types.

/// Implements [`Module`](burn::module::Module), and the traits its derive
/// writes beside it, for a struct whose named fields are all modules, without
/// bounds on the fields' types.
///
/// `#[derive(Module)]` bounds each impl it writes on the fields' types being
/// modules. For types that hold each other through a third (`MapStep2d` holds
/// a `MapDrop2d`, which holds a `MapSeq2d`, which holds `MapStep2d`s) those
/// bounds form a cycle the compiler does not resolve (E0275). One type on each
/// cycle takes this macro in place of the derive: its impls state no bounds,
/// its fields' are checked in the bodies, and the cycle ends there.
///
/// The impls are the derive's own for such a struct, written out.
macro_rules! impl_cyclic_module_struct {
    ($name:ident { $($field:ident),+ $(,)? }) => {
        impl burn::module::Module for $name {
            fn num_params(&self) -> usize {
                let mut num_params = 0;
                $(num_params += burn::module::Module::num_params(&self.$field);)+
                num_params
            }

            fn visit<Visitor: burn::module::ModuleVisitor>(
                &self,
                visitor: &mut Visitor,
            ) {
                $(
                    visitor.enter_module(stringify!($field), concat!("Struct:", stringify!($name)));
                    burn::module::Module::visit(&self.$field, visitor);
                    visitor.exit_module(stringify!($field), concat!("Struct:", stringify!($name)));
                )+
            }

            fn map<Mapper: burn::module::ModuleMapper>(
                self,
                mapper: &mut Mapper,
            ) -> Self {
                $(
                    mapper.enter_module(stringify!($field), concat!("Struct:", stringify!($name)));
                    let $field = burn::module::Module::map(self.$field, mapper);
                    mapper.exit_module(stringify!($field), concat!("Struct:", stringify!($name)));
                )+
                Self { $($field),+ }
            }

            fn collect_devices(
                &self,
                devices: burn::module::Devices,
            ) -> burn::module::Devices {
                $(let devices = burn::module::Module::collect_devices(&self.$field, devices);)+
                devices
            }

            fn to_device(
                self,
                device: &burn::tensor::Device,
            ) -> Self {
                $(let $field = burn::module::Module::to_device(self.$field, device);)+
                Self { $($field),+ }
            }

            fn fork(
                self,
                device: &burn::tensor::Device,
            ) -> Self {
                $(let $field = burn::module::Module::fork(self.$field, device);)+
                Self { $($field),+ }
            }

            fn valid(&self) -> Self {
                $(let $field = burn::module::Module::valid(&self.$field);)+
                Self { $($field),+ }
            }

            fn train(self) -> Self {
                $(let $field = burn::module::Module::train(self.$field);)+
                Self { $($field),+ }
            }

            fn materialize(self) -> Self {
                $(let $field = burn::module::Module::materialize(self.$field);)+
                Self { $($field),+ }
            }
        }

        impl core::fmt::Display for $name {
            fn fmt(
                &self,
                f: &mut core::fmt::Formatter<'_>,
            ) -> core::fmt::Result {
                let formatted = burn::module::ModuleDisplay::format(self, Default::default());
                write!(f, "{}", formatted)
            }
        }

        impl burn::module::ModuleDisplayDefault for $name {
            fn content(
                &self,
                content: burn::module::Content,
            ) -> Option<burn::module::Content> {
                content
                    .set_top_level_type(stringify!($name))
                    $(.add(stringify!($field), &self.$field))+
                    .optional()
            }

            fn num_params(&self) -> usize {
                burn::module::Module::num_params(self)
            }
        }

        impl Clone for $name {
            fn clone(&self) -> Self {
                $(let $field = self.$field.clone();)+
                Self { $($field),+ }
            }
        }

        impl burn::module::ModuleDisplay for $name {}
    };
}

pub(crate) use impl_cyclic_module_struct;
