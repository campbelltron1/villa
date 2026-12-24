// One render through VC3D's CommandLineToolRunner, timed from execute() to toolFinished.
// usage: render_once store surface volumeUrl volumeUuid out revision|- cropX cropY cropW cropH threads
#include "CommandLineToolRunner.hpp"
#include <QApplication>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QTimer>
#include <iostream>
int main(int argc, char** argv)
{
    QApplication app(argc, argv);
    if (argc != 12) return 64;
    const auto a = app.arguments();
    CommandLineToolRunner runner(nullptr, {});
    QObject::connect(&runner, &CommandLineToolRunner::consoleOutputReceived, &app,
                     [](const QString& m) { std::cerr << m.toStdString() << '\n'; });
#ifdef HAS_REVISION
    runner.setRenderVolumeRevision(a[6] == "-" ? QString{} : a[6]);
#else
    if (a[6] != "-") return 65;
#endif
    runner.setOutputPattern(a[5]);
    runner.setStore(a[1], 1.0);
    runner.setSurface(a[2]);
    runner.setVolumePath(a[3]);
    runner.setRenderVolume(a[4], 1.0);
    runner.setRenderParams(1., 0, 33);
    runner.setRenderAdvanced(a[7].toInt(), a[8].toInt(), a[9].toInt(), a[10].toInt(), 0.0, -1);
    runner.setRenderOutputFormat(CommandLineToolRunner::RenderOutputFormat::Zarr);
    runner.setIncludeTifs(false);
    runner.setNextOmpThreads(a[11].toInt());
    QEventLoop loop;
    bool ok = false;
    double seconds = 0;
    QElapsedTimer timer;
    QObject::connect(&runner, &CommandLineToolRunner::toolFinished, &loop,
                     [&](auto, bool success, const QString& m, const QString&, bool) {
                         seconds = timer.nsecsElapsed() / 1e9;
                         std::cerr << m.toStdString() << '\n';
                         ok = success;
                         loop.quit();
                     });
    QTimer::singleShot(900000, &loop, &QEventLoop::quit);
    timer.start();
    if (!runner.execute(CommandLineToolRunner::Tool::RenderTifXYZ, CommandLineToolRunner::ExecutionOptions::silent()))
        return 2;
    loop.exec();
    std::cout << "{\"seconds\":" << seconds << ",\"ok\":" << (ok ? "true" : "false") << "}\n";
    return ok ? 0 : 1;
}
